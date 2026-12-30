//! An EXL3 linear kept as its trellis on a CUDA device, multiplied by exllamav3's kernels.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use half::f16;
use inference_tensor::{CudaStorage, DType, Device, Result, Shape, Storage, Tensor};

use inference_tensor::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr};

use super::{Exl3Codebook, TILE, dense_weight, ffi};
use crate::utils::slice_ptr;
use crate::{
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde, UnquantLinear,
    plan_weight_isq,
};

#[derive(Debug)]
pub struct Exl3Layer {
    // `(in / 16, out / 16, words)` i16 words on the device, with f16 `suh` (in) and `svh` (out)
    trellis: Tensor,
    suh: Tensor,
    svh: Tensor,
    codebook: Exl3Codebook,
    bias: Option<Tensor>,
    // the model's dtype, which a dense reconstruction takes
    dtype: DType,
    // the layer's own widths, when the trellis pads them to 128 blocks: the input is zero-padded, the output cut
    features: (usize, usize),
    // the m buckets whose first launch (which may time the kernel shapes) has run outside a capture
    tuned: AtomicU8,
    // as the first of a fused projection group (q of q, k, v): the group's device tables, built on first use
    group: std::sync::Mutex<Option<GroupTables>>,
    group_tuned: AtomicU8,
    // the decode GEMV's workspace, its stream's
    dgemv_scratch: Option<Tensor>,
}

// the device tables of one input through several EXL3 layers: their trellis, suh and svh addresses and widths
#[derive(Debug)]
struct GroupTables {
    // the other layers' addresses, so a table built for one group is not taken for another
    members: Vec<usize>,
    // each slice's trellis address (at its first column), each layer's suh, each slice's svh (at its first column)
    tables: Tensor,
    // per slice: its width, its layer's width, its layer, its first column, its layer's output offset in columns
    ints: Tensor,
    widths: Vec<usize>,
    slices: usize,
    slice_width: usize,
}

// a fused projection group takes up to this many rows (decode, small batches); larger ones run layer by layer
const GROUP_MAX_ROWS: usize = 16;
// past one row, mul1 tensors up to this rate (a half-integer one counting as the next whole) take the int8 GEMV
// alone, faster than any fused launch
const INT8_MAX_K: usize = 5;
// the decode GEMV's output kinds (exl3_dgemv_instance_exl3.cu) and workspace words (16 MB)
const DGEMV_WS_FLOATS: usize = 4 << 20;
const DGEMV_OUT_F32: i32 = 0;
const DGEMV_MAX_JOBS: usize = 4;
// the decode GEMV's and one-token MoE kernels' most rows (a speculative verify's few tokens; MAX_ROWS)
const DGEMV_MAX_ROWS: usize = 8;
const DGEMV_OUT_F16: i32 = 1;
const DGEMV_OUT_BF16: i32 = 2;
// from this many rows a matmul reconstructs its f16 weight for cuBLAS (exllamav3's AUTO_RECONSTRUCT_THRESHOLD)
const RECON_MIN_ROWS: usize = 144;
// a larger weight (the head) stays on the trellis GEMM rather than reconstruct this many f16 values at once
const RECON_MAX_VALUES: usize = 64 << 20;
// the int8 weights a prefill product holds at once (bytes), so a 27B's MLP takes it and the head does not
const RECON_MAX_I8_VALUES: usize = 256 << 20;
// int8 levels either side of zero
const I8_LEVELS: f32 = 127.0;

// the launcher's autotune buckets: powers of two up to 16 rows, then 16-row steps capped at 64
fn tune_bucket(m: usize) -> u8 {
    match m.max(2) {
        m @ ..=16 => m.next_power_of_two().trailing_zeros() as u8,
        m => 4 + m.div_ceil(16).min(4) as u8 - 1,
    }
}

// one zeroed workspace per stream, made by the first layer built on it (outside any capture) and never regrown, since
// captured graphs hold its address
// the largest |value| mul1 decodes to, the int8 prefill's weight scale
fn mul1_bound() -> f32 {
    static BOUND: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *BOUND.get_or_init(|| {
        super::ring::codebook()
            .iter()
            .fold(0f32, |m, v| m.max(v.abs()))
    })
}

static DGEMV_WORKSPACES: std::sync::Mutex<Vec<(usize, Tensor)>> = std::sync::Mutex::new(Vec::new());

fn dgemv_workspace(device: &Device) -> Result<Option<Tensor>> {
    let Device::Cuda(dev) = device else {
        return Ok(None);
    };
    let stream = dev.cuda_stream().cu_stream() as usize;
    let mut all = DGEMV_WORKSPACES.lock().unwrap();
    if let Some((_, ws)) = all.iter().find(|(s, _)| *s == stream) {
        return Ok(Some(ws.clone()));
    }
    let ws = Tensor::zeros(DGEMV_WS_FLOATS, DType::F32, device)?;
    all.push((stream, ws.clone()));
    Ok(Some(ws))
}

// a decode GEMV output of `n` in `out` and its device address
//
// SAFETY: the caller's kernel writes every element before anything reads it
unsafe fn dgemv_output(
    dev: &inference_tensor::CudaDevice,
    out: DType,
    n: usize,
) -> Result<(CudaStorage, u64)> {
    // SAFETY: as the caller promises
    Ok(unsafe {
        match out {
            DType::F32 => {
                let y = dev.alloc::<f32>(n)?;
                let p = slice_ptr(&y, 0).0;
                (CudaStorage::wrap_cuda_slice(y, dev.clone()), p)
            }
            DType::F16 => {
                let y = dev.alloc::<f16>(n)?;
                let p = slice_ptr(&y, 0).0;
                (CudaStorage::wrap_cuda_slice(y, dev.clone()), p)
            }
            _ => {
                let y = dev.alloc::<half::bf16>(n)?;
                let p = slice_ptr(&y, 0).0;
                (CudaStorage::wrap_cuda_slice(y, dev.clone()), p)
            }
        }
    })
}

fn dgemv_out_kind(out: DType) -> i32 {
    match out {
        DType::F32 => DGEMV_OUT_F32,
        DType::F16 => DGEMV_OUT_F16,
        _ => DGEMV_OUT_BF16,
    }
}

impl Exl3Layer {
    pub fn new_on_device(
        trellis: Tensor,
        suh: Tensor,
        svh: Tensor,
        codebook: Exl3Codebook,
        bias: Option<Tensor>,
        dtype: DType,
    ) -> Result<Self> {
        ffi::ensure_loaded().map_err(inference_tensor::Error::msg)?;
        let d = trellis.dims();
        let features = (d[0] * 16, d[1] * 16);
        let dgemv_scratch = dgemv_workspace(trellis.device())?;
        Ok(Self {
            trellis: trellis.to_dtype(DType::I16)?.contiguous()?,
            suh: suh.to_dtype(DType::F16)?.contiguous()?,
            svh: svh.to_dtype(DType::F16)?.contiguous()?,
            codebook,
            bias,
            dtype,
            features,
            tuned: AtomicU8::new(0),
            group: std::sync::Mutex::new(None),
            group_tuned: AtomicU8::new(0),
            dgemv_scratch,
        })
    }

    // up to DGEMV_MAX_ROWS unpadded rows through the decode GEMV, in `out` (f32, f16, or bf16 from a bf16 `x`); None
    // where it does not run
    fn dgemv(&self, x: &Tensor, out: DType) -> Result<Option<Tensor>> {
        Ok(Self::dgemv_jobs(&[self], x, out)?.map(|mut ys| ys.remove(0)))
    }

    // up to DGEMV_MAX_ROWS rows through `layers` (one k, at most DGEMV_MAX_JOBS) in one decode GEMV launch, each
    // output `(rows, n)` in `out`; None where it does not run
    fn dgemv_jobs(layers: &[&Self], x: &Tensor, out: DType) -> Result<Option<Vec<Tensor>>> {
        let first = layers[0];
        let (Device::Cuda(dev), Some(scratch)) = (x.device(), &first.dgemv_scratch) else {
            return Ok(None);
        };
        let (k, _, words) = first.dims();
        let rows = x.elem_count() / k;
        if rows > DGEMV_MAX_ROWS
            || layers.len() > DGEMV_MAX_JOBS
            || layers.iter().any(|l| {
                let (lk, _, lw) = l.dims();
                l.padded() || lk != k || lw != words || l.codebook != first.codebook
            })
        {
            return Ok(None);
        }
        let x = x.contiguous()?;
        let x_bf16 = x.dtype() == DType::BF16;
        let (x_s, x_l) = x.storage_and_layout();
        let (w_s, w_l) = scratch.storage_and_layout();
        let (Storage::Cuda(x_c), Storage::Cuda(w_c)) = (&*x_s, &*w_s) else {
            inference_tensor::bail!("an EXL3 layer's tensors live on CUDA");
        };
        let (xp, _x) = if x_bf16 {
            slice_ptr(x_c.as_cuda_slice::<half::bf16>()?, x_l.start_offset())
        } else {
            slice_ptr(x_c.as_cuda_slice::<f16>()?, x_l.start_offset())
        };
        let (sp, _w) = slice_ptr(w_c.as_cuda_slice::<f32>()?, w_l.start_offset());
        let held = layers
            .iter()
            .map(|l| {
                let (t, u, v) = (
                    l.trellis.storage_and_layout(),
                    l.suh.storage_and_layout(),
                    l.svh.storage_and_layout(),
                );
                (t, u, v)
            })
            .collect::<Vec<_>>();
        let mut guards = Vec::new();
        let (mut b, mut suh, mut svh) = (vec![], vec![], vec![]);
        for ((t_s, t_l), (u_s, u_l), (v_s, v_l)) in &held {
            let (Storage::Cuda(t_c), Storage::Cuda(u_c), Storage::Cuda(v_c)) =
                (&**t_s, &**u_s, &**v_s)
            else {
                inference_tensor::bail!("an EXL3 layer's tensors live on CUDA");
            };
            let (bp, gb) = slice_ptr(t_c.as_cuda_slice::<i16>()?, t_l.start_offset());
            let (up, gu) = slice_ptr(u_c.as_cuda_slice::<f16>()?, u_l.start_offset());
            let (vp, gv) = slice_ptr(v_c.as_cuda_slice::<f16>()?, v_l.start_offset());
            guards.extend([gb, gu, gv]);
            b.push(bp);
            suh.push(up);
            svh.push(vp);
        }
        let (mut outs, mut yp, mut ns) = (vec![], vec![], vec![]);
        for l in layers {
            let n = l.dims().1;
            // SAFETY: the kernel writes every output
            let (y, p) = unsafe { dgemv_output(dev, out, rows * n)? };
            outs.push((y, n));
            yp.push(p);
            ns.push(n as i32);
        }
        // SAFETY: the pointers are the layers' live device tensors (held above; trellis k/16 x n/16 x words, suh k,
        // svh n), x k, the stream's workspace and each output n, all on this device's stream
        let ran = unsafe {
            ffi::launch_exl3_dgemv(
                xp as *const c_void,
                x_bf16,
                rows as i32,
                layers.len() as i32,
                b.as_ptr() as *const *const u16,
                suh.as_ptr() as *const *const f16,
                svh.as_ptr() as *const *const f16,
                yp.as_ptr() as *const *mut c_void,
                ns.as_ptr(),
                k as i32,
                words as i32,
                first.codebook as i32,
                sp as *mut f32,
                DGEMV_WS_FLOATS as i64,
                dgemv_out_kind(out),
                dev.cuda_stream().cu_stream(),
            )
        };
        drop((_x, _w, guards));
        drop(held);
        if ran < 0 {
            return Ok(None);
        }
        Ok(Some(
            outs.into_iter()
                .map(|(storage, n)| Tensor::from((Storage::Cuda(storage), Shape::from((rows, n)))))
                .collect(),
        ))
    }

    fn dims(&self) -> (usize, usize, usize) {
        let d = self.trellis.dims();
        (d[0] * 16, d[1] * 16, d[2])
    }

    /// This layer as an `in_features -> out_features` linear whose trellis pads both sides to 128-wide blocks
    /// (exllamav3's layout for other widths); a bias of the padded width is cut too.
    pub fn with_features(mut self, in_features: usize, out_features: usize) -> Result<Self> {
        let (k, n, _) = self.dims();
        if in_features > k || out_features > n || k - in_features >= 128 || n - out_features >= 128
        {
            inference_tensor::bail!(
                "a {k} -> {n} trellis does not pad a {in_features} -> {out_features} linear"
            );
        }
        if let Some(bias) = &self.bias
            && bias.dim(0)? != out_features
        {
            self.bias = Some(bias.narrow(0, 0, out_features)?);
        }
        self.features = (in_features, out_features);
        Ok(self)
    }

    fn padded(&self) -> bool {
        let (k, n, _) = self.dims();
        self.features != (k, n)
    }

    /// `xs` through this layer and `others` in one launch (q, k and v: one input, their own rotations and widths),
    /// each output shaped as its layer's own; None where the layers or the batch do not fuse.
    pub fn fused_group(&self, others: &[&Self], xs: &Tensor) -> Result<Option<Vec<Tensor>>> {
        let Device::Cuda(dev) = xs.device() else {
            return Ok(None);
        };
        let layers = std::iter::once(self)
            .chain(others.iter().copied())
            .collect::<Vec<_>>();
        let (k, _, words) = self.dims();
        let rows = xs.elem_count() / k;
        if rows <= DGEMV_MAX_ROWS && layers.iter().all(|l| l.dtype == self.dtype) {
            let out = match (self.dtype, xs.dtype()) {
                (DType::F16, _) => DType::F16,
                (_, DType::BF16) => DType::BF16,
                _ => DType::F32,
            };
            let x = xs.reshape((rows, k))?;
            let x = if out == DType::BF16 {
                x
            } else {
                x.to_dtype(DType::F16)?
            };
            if let Some(ys) = Self::dgemv_jobs(&layers, &x, out)? {
                let lead = &xs.dims()[..xs.rank() - 1];
                return ys
                    .into_iter()
                    .zip(&layers)
                    .map(|(y, l)| {
                        let mut y = y.to_dtype(xs.dtype())?;
                        let mut dims = lead.to_vec();
                        dims.push(l.dims().1);
                        y = y.reshape(dims)?;
                        if let Some(bias) = &l.bias {
                            y = y.broadcast_add(&bias.to_dtype(xs.dtype())?)?;
                        }
                        Ok(y)
                    })
                    .collect::<Result<Vec<_>>>()
                    .map(Some);
            }
        }
        let int8 =
            rows > 1 && self.codebook == Exl3Codebook::Mul1 && words.div_ceil(16) <= INT8_MAX_K;
        if int8
            || layers.iter().any(|l| l.padded())
            || layers.iter().any(|l| {
                let (lk, _, lw) = l.dims();
                lk != k || lw != words || l.codebook != self.codebook || l.dtype != self.dtype
            })
        {
            return Ok(None);
        }
        let capturing = dev.cuda_stream().capture_status().map_err(inference_tensor::Error::wrap)?
            != inference_tensor::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let members = others
            .iter()
            .map(|l| *l as *const Self as usize)
            .collect::<Vec<_>>();
        let mut group = self.group.lock().unwrap();
        if group.as_ref().is_none_or(|g| g.members != members) {
            // building copies the tables to the device, which a capture must not record
            if capturing {
                return Ok(None);
            }
            let widths = layers.iter().map(|l| l.dims().1).collect::<Vec<_>>();
            // equal slices of the narrowest layer's width spread the layers evenly over the grid
            let slice_width = widths.iter().copied().min().unwrap_or(0);
            if widths.iter().any(|w| w % slice_width != 0) || slice_width % 128 != 0 {
                return Ok(None);
            }
            let (mut trellis, mut svh) = (Vec::new(), Vec::new());
            let mut ints = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            let mut prefix = 0;
            for (src, (l, &width)) in layers.iter().zip(&widths).enumerate() {
                let (t, v) = (
                    device_address::<i16>(&l.trellis)?,
                    device_address::<f16>(&l.svh)?,
                );
                for col in (0..width).step_by(slice_width) {
                    // a tile column is `words` uint16 apart within a row of tiles
                    trellis.push(t + (col / 16 * words * 2) as i64);
                    svh.push(v + (col * 2) as i64);
                    for (list, value) in ints.iter_mut().zip([slice_width, width, src, col, prefix])
                    {
                        list.push(value as i32);
                    }
                }
                prefix += width;
            }
            let slices = trellis.len();
            let mut addresses = trellis;
            for l in &layers {
                addresses.push(device_address::<f16>(&l.suh)?);
            }
            addresses.extend(svh);
            let len = addresses.len();
            *group = Some(GroupTables {
                members,
                tables: Tensor::from_vec(addresses, len, xs.device())?,
                ints: Tensor::from_vec(ints.concat(), 5 * slices, xs.device())?,
                widths,
                slices,
                slice_width,
            });
        }
        // built at any size, so a prefill builds what the decode graphs, captured later, launch with
        if rows > GROUP_MAX_ROWS {
            return Ok(None);
        }
        let group = group.as_ref().unwrap();
        // bf16 activations go in and come out as they are; the kernels round them through f16 and f32 alike
        let native = xs.dtype() == DType::BF16 && self.dtype != DType::F16;
        let x = xs.reshape((rows, k))?;
        let x = if native { x } else { x.to_dtype(DType::F16)? }.contiguous()?;
        let out = match (native, self.dtype) {
            (true, _) => DType::BF16,
            (false, DType::F16) => DType::F16,
            _ => DType::F32,
        };
        let outs = if out == DType::F16 {
            self.group_matmul::<f16>(group, &x, rows, false)?
        } else {
            self.group_matmul::<f32>(group, &x, rows, out == DType::BF16)?
        };
        let lead = &xs.dims()[..xs.rank() - 1];
        let mut start = 0;
        let mut shaped = Vec::with_capacity(layers.len());
        for (l, &width) in layers.iter().zip(&group.widths) {
            let len = rows * width;
            let mut y = outs.narrow(0, start, len)?.to_dtype(xs.dtype())?;
            start += len;
            let mut dims = lead.to_vec();
            dims.push(width);
            y = y.reshape(dims)?;
            if let Some(bias) = &l.bias {
                y = y.broadcast_add(&bias.to_dtype(xs.dtype())?)?;
            }
            shaped.push(y);
        }
        Ok(Some(shaped))
    }

    // the group's outputs end to end (each `rows x width`), in `T` (f16 or f32), or in bf16 from a bf16 `x` when
    // `bf16` (`T` f32, the kernels' scratch then)
    fn group_matmul<T>(
        &self,
        group: &GroupTables,
        x: &Tensor,
        rows: usize,
        bf16: bool,
    ) -> Result<Tensor>
    where
        T: inference_tensor::cuda_backend::CudaDType
            + inference_tensor::cuda::cudarc::driver::DeviceRepr,
    {
        let Device::Cuda(dev) = x.device() else {
            inference_tensor::bail!("an EXL3 layer multiplies on CUDA");
        };
        let (k, _, words) = self.dims();
        let (sources, slices) = (group.widths.len(), group.slices);
        let total = group.widths.iter().sum::<usize>();
        let (x_s, x_l) = x.storage_and_layout();
        let (t_s, t_l) = group.tables.storage_and_layout();
        let (i_s, i_l) = group.ints.storage_and_layout();
        let (Storage::Cuda(x_c), Storage::Cuda(t_c), Storage::Cuda(i_c)) = (&*x_s, &*t_s, &*i_s)
        else {
            inference_tensor::bail!("an EXL3 layer's tensors live on CUDA");
        };
        // SAFETY: the kernels write each layer's rotated input before reading it, every output, and every address
        let a_had = unsafe { dev.alloc::<f16>(sources * rows * k)? };
        let c_fp32 = size_of::<T>() == size_of::<f32>();
        // SAFETY: as above
        let c = unsafe { dev.alloc::<T>(rows * total)? };
        // SAFETY: as above
        let c_bf = unsafe { dev.alloc::<half::bf16>(if bf16 { rows * total } else { 0 })? };
        // SAFETY: as above
        let c_ptrs = unsafe { dev.alloc::<u64>(slices * if bf16 { 2 } else { 1 })? };
        let (a, _a) = if bf16 {
            slice_ptr(x_c.as_cuda_slice::<half::bf16>()?, x_l.start_offset())
        } else {
            slice_ptr(x_c.as_cuda_slice::<f16>()?, x_l.start_offset())
        };
        let tables = t_c.as_cuda_slice::<i64>()?;
        let (b_list, _b) = slice_ptr(tables, t_l.start_offset());
        let (suh_list, _u) = slice_ptr(tables, t_l.start_offset() + slices);
        let (svh_list, _v) = slice_ptr(tables, t_l.start_offset() + slices + sources);
        let (ints, _i) = slice_ptr(i_c.as_cuda_slice::<i32>()?, i_l.start_offset());
        let (had, _h) = slice_ptr(&a_had, 0);
        let (c_p, _c) = slice_ptr(&c, 0);
        let (c_bf_p, _cb) = slice_ptr(&c_bf, 0);
        let (ptrs, _p) = slice_ptr(&c_ptrs, 0);
        let bucket = 1u8 << tune_bucket(rows);
        // a first launch may time candidates (synchronizing, allocating), which no other thread's capture may see
        let scope = (self.group_tuned.load(Ordering::Relaxed) & bucket == 0)
            .then(inference_tensor::cuda_backend::context_wide_scope)
            .flatten();
        // SAFETY: the pointers are the live device buffers above (A rows x k, the tables 2 x slices + sources, the
        // ints 5 x slices, the scratch sources x rows x k, C (and C_bf) rows x total, c_ptrs a list per output), and
        // the tables address the group's own tensors
        let ran = unsafe {
            ffi::launch_exl3_mgemm_sliced(
                a as *const c_void,
                b_list as *const u64,
                suh_list as *const u64,
                svh_list as *const u64,
                ints as *const i32,
                sources as i32,
                slices as i32,
                group.slice_width as i32,
                c_p as *mut c_void,
                ptrs as *mut u64,
                rows as i32,
                k as i32,
                words as i32,
                self.codebook as i32,
                c_fp32,
                had as *mut f16,
                bf16,
                if bf16 {
                    c_bf_p as *mut c_void
                } else {
                    std::ptr::null_mut()
                },
                dev.cuda_stream().cu_stream(),
            )
        };
        if ran < 0 {
            inference_tensor::bail!(
                "no EXL3 kernel fits {slices} fused {k}-wide slices at {words} words a tile"
            );
        }
        if scope.is_some() {
            self.group_tuned.fetch_or(bucket, Ordering::Relaxed);
        }
        drop((scope, _a, _b, _u, _v, _i, _h, _c, _cb, _p));
        let storage = if bf16 {
            CudaStorage::wrap_cuda_slice(c_bf, dev.clone())
        } else {
            CudaStorage::wrap_cuda_slice(c, dev.clone())
        };
        Ok(Tensor::from((
            Storage::Cuda(storage),
            Shape::from(rows * total),
        )))
    }

    // `x` (`m x in`, f16, contiguous) times the weight, `m x out` in f16 for an f16 model (as the kernels write it),
    // else f32
    // `x` (`rows x k`, f16) times the weight reconstructed to f16 (rotated basis) by one cuBLAS GEMM between the input
    // and output rotations, f32 out; None below RECON_MIN_ROWS, past RECON_MAX_VALUES, or for a rate it does not take
    fn recon_matmul(&self, x: &Tensor) -> Result<Option<Tensor>> {
        let Device::Cuda(dev) = x.device() else {
            return Ok(None);
        };
        let (k, n, words) = self.dims();
        let rows = x.dim(0)?;
        // mul1 at 2 to 4 bpw runs on int8 tensor cores: its weights are codebook values, one scale covers them
        let int8 = self.codebook == Exl3Codebook::Mul1
            && words % 16 == 0
            && (2..=4).contains(&(words / 16));
        let cap = if int8 {
            RECON_MAX_I8_VALUES
        } else {
            RECON_MAX_VALUES
        };
        if rows < RECON_MIN_ROWS || k * n > cap {
            return Ok(None);
        }
        let (x_s, x_l) = x.storage_and_layout();
        let (t_s, t_l) = self.trellis.storage_and_layout();
        let (u_s, u_l) = self.suh.storage_and_layout();
        let (v_s, v_l) = self.svh.storage_and_layout();
        let (Storage::Cuda(x_c), Storage::Cuda(t_c), Storage::Cuda(u_c), Storage::Cuda(v_c)) =
            (&*x_s, &*t_s, &*u_s, &*v_s)
        else {
            inference_tensor::bail!("an EXL3 layer's tensors live on CUDA");
        };
        // a bf16 x is rotated as read and the output rotated into bf16, the same values as casting around f16 and f32
        let bf16 = x.dtype() == DType::BF16;
        let (xp, _x) = if bf16 {
            slice_ptr(x_c.as_cuda_slice::<half::bf16>()?, x_l.start_offset())
        } else {
            slice_ptr(x_c.as_cuda_slice::<f16>()?, x_l.start_offset())
        };
        let (tp, _t) = slice_ptr(t_c.as_cuda_slice::<i16>()?, t_l.start_offset());
        let (up, _u) = slice_ptr(u_c.as_cuda_slice::<f16>()?, u_l.start_offset());
        let (vp, _v) = slice_ptr(v_c.as_cuda_slice::<f16>()?, v_l.start_offset());
        // SAFETY: the kernels write every element before anything reads it
        let (xh, y) = unsafe { (dev.alloc::<f16>(rows * k)?, dev.alloc::<f32>(rows * n)?) };
        let (xhp, _xh) = slice_ptr(&xh, 0);
        let (yp, _y) = slice_ptr(&y, 0);
        let stream = dev.cuda_stream().cu_stream();
        // SAFETY: the pointers span their buffers (x rows x k, suh k, xh rows x k), on this stream
        unsafe {
            ffi::launch_exl3_had_in(
                xp as *const c_void,
                bf16,
                xhp as *mut f16,
                up as *const f16,
                rows as i32,
                k as i32,
                stream,
            );
        }
        let ran = if int8 {
            self.int8_product(dev, xhp, tp, yp, rows)?
        } else {
            self.f16_product(dev, xhp, tp, yp, rows)?
        };
        if !ran {
            return Ok(None);
        }
        // SAFETY: the bf16 output (rows x n) is written whole by the rotation
        let out = if bf16 {
            Some(unsafe { dev.alloc::<half::bf16>(rows * n)? })
        } else {
            None
        };
        let o_ptr = out.as_ref().map(|o| slice_ptr(o, 0));
        let op = o_ptr.as_ref().map_or(0, |(p, _)| *p);
        // SAFETY: as above
        unsafe {
            ffi::launch_exl3_had_out(
                yp as *mut f32,
                op as *mut c_void,
                vp as *const f16,
                rows as i32,
                n as i32,
                stream,
            );
        }
        drop((_x, _t, _u, _v, _xh, _y, o_ptr));
        drop(xh);
        let shape = Shape::from((rows, n));
        Ok(Some(match out {
            Some(o) => Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(o, dev.clone())),
                shape,
            )),
            None => Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(y, dev.clone())),
                shape,
            )),
        }))
    }

    // y (rows x n, f32) = xh (rows x k, rotated f16) times the f16 reconstruction; false for a rate it does not take
    fn f16_product(
        &self,
        dev: &inference_tensor::CudaDevice,
        xhp: u64,
        tp: u64,
        yp: u64,
        rows: usize,
    ) -> Result<bool> {
        use inference_tensor::cuda_backend::cudarc::cublas::{result, sys};
        let (k, n, words) = self.dims();
        let stream = dev.cuda_stream().cu_stream();
        // SAFETY: written whole by the reconstruction before the product reads it
        let w = unsafe { dev.alloc::<f16>(k * n)? };
        let (wp, _w) = slice_ptr(&w, 0);
        // SAFETY: the trellis is k / 16 x n / 16 tiles of `words` u16 and w k x n, on this stream
        let ran = unsafe {
            ffi::launch_exl3_reconstruct(
                wp as *mut f16,
                tp as *const u16,
                k as i32,
                n as i32,
                words as i32,
                self.codebook as i32,
                stream,
            )
        };
        if ran < 0 {
            return Ok(false);
        }
        let (alpha, beta) = (1.0f32, 0.0f32);
        // column-major: y^T (n x rows) = w^T (n x k, row-major w is its column-major transpose) times xh^T (k x rows)
        // SAFETY: the pointers span their buffers, on the blas handle's stream
        unsafe {
            result::gemm_ex(
                *dev.cublas_handle().handle(),
                sys::cublasOperation_t::CUBLAS_OP_N,
                sys::cublasOperation_t::CUBLAS_OP_N,
                n as i32,
                rows as i32,
                k as i32,
                (&raw const alpha).cast(),
                wp as *const _,
                sys::cudaDataType_t::CUDA_R_16F,
                n as i32,
                xhp as *const _,
                sys::cudaDataType_t::CUDA_R_16F,
                k as i32,
                (&raw const beta).cast(),
                yp as *mut _,
                sys::cudaDataType_t::CUDA_R_32F,
                n as i32,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        }
        .map_err(|e| inference_tensor::Error::Cuda(Box::new(e)))?;
        drop(_w);
        Ok(true)
    }

    // y (rows x n, f32) = xh (rows x k, rotated f16) times the weights on int8 tensor cores: the trellis decoded
    // straight to transposed int8 at the codebook's scale, xh at one scale a row, int32 products rescaled
    fn int8_product(
        &self,
        dev: &inference_tensor::CudaDevice,
        xhp: u64,
        tp: u64,
        yp: u64,
        rows: usize,
    ) -> Result<bool> {
        use inference_tensor::cuda_backend::cudarc::cublas::{result, sys};
        let (k, n, words) = self.dims();
        let stream = dev.cuda_stream().cu_stream();
        let bound = mul1_bound();
        // SAFETY: each buffer is written whole before it is read
        let (wq, xq, rs, ci) = unsafe {
            (
                dev.alloc::<i8>(n * k)?,
                dev.alloc::<i8>(rows * k)?,
                dev.alloc::<f32>(rows)?,
                dev.alloc::<i32>(rows * n)?,
            )
        };
        let (wqp, _wq) = slice_ptr(&wq, 0);
        let (xqp, _xq) = slice_ptr(&xq, 0);
        let (rsp, _rs) = slice_ptr(&rs, 0);
        let (cip, _ci) = slice_ptr(&ci, 0);
        // SAFETY: the trellis is k / 16 x n / 16 tiles of `words` u16, wq n x k, xh and xq rows x k, rs rows, on this
        // stream
        let ran = unsafe {
            ffi::launch_exl3_trellis_wt_i8(
                tp as *const u16,
                wqp as *mut i8,
                I8_LEVELS / bound,
                k as i32,
                n as i32,
                words as i32,
                self.codebook as i32,
                stream,
            )
        };
        if ran < 0 {
            return Ok(false);
        }
        // SAFETY: as above
        unsafe {
            ffi::launch_exl3_quant_rows_i8(
                xhp as *const f16,
                xqp as *mut i8,
                rsp as *mut f32,
                rows as i32,
                k as i32,
                stream,
            );
        }
        let (alpha, beta) = (1i32, 0i32);
        // column-major: ci^T (n x rows) = wq^T (wq n x k row-major is k x n column-major, transposed) times xq^T
        // SAFETY: the pointers span their buffers, on the blas handle's stream
        unsafe {
            result::gemm_ex(
                *dev.cublas_handle().handle(),
                sys::cublasOperation_t::CUBLAS_OP_T,
                sys::cublasOperation_t::CUBLAS_OP_N,
                n as i32,
                rows as i32,
                k as i32,
                (&raw const alpha).cast(),
                wqp as *const _,
                sys::cudaDataType_t::CUDA_R_8I,
                k as i32,
                xqp as *const _,
                sys::cudaDataType_t::CUDA_R_8I,
                k as i32,
                (&raw const beta).cast(),
                cip as *mut _,
                sys::cudaDataType_t::CUDA_R_32I,
                n as i32,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32I,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        }
        .map_err(|e| inference_tensor::Error::Cuda(Box::new(e)))?;
        // SAFETY: ci and y rows x n, rs rows, on this stream
        unsafe {
            ffi::launch_exl3_dequant_i32(
                cip as *const i32,
                yp as *mut f32,
                rsp as *const f32,
                bound / I8_LEVELS,
                rows as i32,
                n as i32,
                stream,
            );
        }
        drop((_wq, _xq, _rs, _ci));
        Ok(true)
    }

    fn matmul(&self, x: &Tensor) -> Result<Tensor> {
        if self.dtype == DType::F16 {
            self.matmul_into::<f16>(x, false)
        } else {
            self.matmul_into::<f32>(x, true)
        }
    }

    fn matmul_into<T>(&self, x: &Tensor, c_fp32: bool) -> Result<Tensor>
    where
        T: inference_tensor::cuda_backend::CudaDType
            + inference_tensor::cuda::cudarc::driver::DeviceRepr,
    {
        let Device::Cuda(dev) = x.device() else {
            inference_tensor::bail!("an EXL3 layer multiplies on CUDA");
        };
        let (k, n, words) = self.dims();
        let m = x.dim(0)?;
        let (x_s, x_l) = x.storage_and_layout();
        let (t_s, t_l) = self.trellis.storage_and_layout();
        let (u_s, u_l) = self.suh.storage_and_layout();
        let (v_s, v_l) = self.svh.storage_and_layout();
        let (Storage::Cuda(x_c), Storage::Cuda(t_c), Storage::Cuda(u_c), Storage::Cuda(v_c)) =
            (&*x_s, &*t_s, &*u_s, &*v_s)
        else {
            inference_tensor::bail!("an EXL3 layer's tensors live on CUDA");
        };
        // SAFETY: the kernels write all of the input's rotation before reading it, and all of C
        let a_had = unsafe { dev.alloc::<f16>(m * k)? };
        // SAFETY: as above
        let out = unsafe { dev.alloc::<T>(m * n)? };
        let (a, _a) = slice_ptr(x_c.as_cuda_slice::<f16>()?, x_l.start_offset());
        let (b, _b) = slice_ptr(t_c.as_cuda_slice::<i16>()?, t_l.start_offset());
        let (suh, _u) = slice_ptr(u_c.as_cuda_slice::<f16>()?, u_l.start_offset());
        let (svh, _v) = slice_ptr(v_c.as_cuda_slice::<f16>()?, v_l.start_offset());
        let (had, _h) = slice_ptr(&a_had, 0);
        let (c, _c) = slice_ptr(&out, 0);
        let bucket = 1u8 << tune_bucket(m);
        // a first launch may time candidates (synchronizing, allocating), which no other thread's capture may see
        let scope = (self.tuned.load(Ordering::Relaxed) & bucket == 0)
            .then(inference_tensor::cuda_backend::context_wide_scope)
            .flatten();
        // SAFETY: the pointers are the live device buffers above, sized as the kernel reads them (A m x k, the trellis
        // k/16 x n/16 x words, suh k, svh n, the scratch m x k, C m x n f32), all on this device's stream
        let ran = unsafe {
            ffi::launch_exl3_gemm(
                a as *const f16,
                b as *const u16,
                c as *mut std::ffi::c_void,
                m as i32,
                k as i32,
                n as i32,
                words as i32,
                self.codebook as i32,
                c_fp32,
                suh as *const f16,
                had as *mut f16,
                svh as *const f16,
                dev.cuda_stream().cu_stream(),
            )
        };
        if ran < 0 {
            inference_tensor::bail!("no EXL3 kernel fits {m} x {k} -> {n} at {words} words a tile");
        }
        if scope.is_some() {
            self.tuned.fetch_or(bucket, Ordering::Relaxed);
        }
        drop(scope);
        drop((_a, _b, _u, _v, _h, _c));
        Ok(Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
            Shape::from((m, n)),
        )))
    }

    fn dense(&self, device: &Device) -> Result<Tensor> {
        let (in_features, out_features) = self.features;
        dense_weight(
            &self.trellis,
            &self.suh,
            &self.svh,
            self.codebook,
            self.dtype,
            device,
        )?
        .narrow(0, 0, out_features)?
        .narrow(1, 0, in_features)
    }
}

impl QuantMethod for Exl3Layer {
    fn exl3_layer(&self) -> Option<&Exl3Layer> {
        Some(self)
    }

    fn new(_: QuantMethodConfig) -> Result<Self> {
        inference_tensor::bail!(
            "an EXL3 layer is built from its checkpoint tensors, by exl3::linear_b"
        )
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        self.dense(self.trellis.device())
    }

    fn forward_raw(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.dims().to_vec();
        let (k, _, _) = self.dims();
        let (in_features, n) = self.features;
        let rows = x.elem_count() / in_features;
        if rows <= DGEMV_MAX_ROWS {
            let out = match (self.dtype, x.dtype()) {
                (DType::F16, _) => DType::F16,
                (_, DType::BF16) => DType::BF16,
                _ => DType::F32,
            };
            let row = x.reshape((rows, in_features))?;
            let row = if out == DType::BF16 {
                row
            } else {
                row.to_dtype(DType::F16)?
            };
            if let Some(y) = self.dgemv(&row, out)? {
                let mut y = y.to_dtype(x.dtype())?;
                if let Some(bias) = &self.bias {
                    y = y.broadcast_add(&bias.to_dtype(x.dtype())?)?;
                }
                let mut out_dims = dims[..dims.len() - 1].to_vec();
                out_dims.push(n);
                return y.reshape(out_dims);
            }
        }
        // an unpadded bf16 x takes the reconstruction without casts either side
        let direct = if x.dtype() == DType::BF16 && in_features == k {
            self.recon_matmul(&x.reshape((rows, k))?.contiguous()?)?
        } else {
            None
        };
        let mut y = match direct {
            Some(y) => y,
            None => {
                let x16 = x
                    .reshape((rows, in_features))?
                    .to_dtype(DType::F16)?
                    .pad_with_zeros(1, 0, k - in_features)?
                    .contiguous()?;
                match self.recon_matmul(&x16)? {
                    Some(y) => y,
                    None => self.matmul(&x16)?,
                }
            }
        };
        if self.padded() {
            y = y.narrow(1, 0, n)?;
        }
        let mut y = y.to_dtype(x.dtype())?;
        if let Some(bias) = &self.bias {
            y = y.broadcast_add(&bias.to_dtype(x.dtype())?)?;
        }
        let mut out_dims = dims[..dims.len() - 1].to_vec();
        out_dims.push(n);
        y.reshape(out_dims)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        inference_tensor::bail!("an EXL3 layer does not take weight deltas")
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (self.dtype, self.trellis.device().clone())
    }

    fn has_bias(&self) -> bool {
        self.bias.is_some()
    }

    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        let (k, n) = self.features;
        Ok(plan_weight_isq(
            self.dtype,
            self.trellis.device().clone(),
            vec![n, k],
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
        if dtype.is_none() && device.is_cuda() {
            let bias = self
                .bias
                .as_ref()
                .map(|b| b.to_device(&device))
                .transpose()?;
            return Ok(Arc::new(
                Self::new_on_device(
                    self.trellis.to_device(&device)?,
                    self.suh.to_device(&device)?,
                    self.svh.to_device(&device)?,
                    self.codebook,
                    bias,
                    self.dtype,
                )?
                .with_features(self.features.0, self.features.1)?,
            ));
        }
        let weight = self.dense(&Device::Cpu)?;
        let bias = self
            .bias
            .as_ref()
            .map(|b| b.to_device(&Device::Cpu))
            .transpose()?;
        Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
            inference_tensor::nn::Linear::new(weight, bias),
        ))?)
        .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }
}

// UQFF has no EXL3 form; an ISQ'd copy serializes as its new type
impl QuantizedSerde for Exl3Layer {
    fn name(&self) -> &'static str {
        "exl3-layer"
    }
}

/// One projection of every expert of a MoE layer, each kept as its trellis, multiplied by exllamav3's indexed
/// multi-matrix kernel: slot j takes its token's row times the expert its index names.
#[derive(Debug)]
pub struct Exl3Experts {
    // per expert: `(in / 16, out / 16, words)` i16, f16 `suh` (in), f16 `svh` (out); empty when the experts live in
    // host memory (`host`)
    trellis: Vec<Tensor>,
    suh: Vec<Tensor>,
    svh: Vec<Tensor>,
    // every expert's trellis `(in / 16, out / 16, words)`
    shape: [usize; 3],
    experts: usize,
    device: Device,
    // the experts in page-locked host memory mapped into the device, which the kernels read over the bus
    host: Option<CudaSlice<u8>>,
    // the hot ones of those in device slots
    cache: Option<Arc<std::sync::Mutex<super::host_cache::HostCache>>>,
    // the device addresses of the trellises, then the `suh`s, then the `svh`s, as the kernel reads them
    tables: Tensor,
    codebook: Exl3Codebook,
    dtype: DType,
    tuned: AtomicU8,
    // the m buckets the grouped path has launched outside a capture
    grouped_tuned: AtomicU8,
    // the decode kernels' workspace, its stream's
    dgemv_ws: Option<Tensor>,
}

// past this many slots (outside a graph pass) each expert multiplies its tokens' rows together (SlotGroups)
const GROUPED_MIN_SLOTS: usize = 64;
// exllamav3's fused decode MoE takes up to this many tokens (its MAX_BSZN) and 256 slots
const FUSED_MAX_TOKENS: usize = 8;
const FUSED_MAX_SLOTS: usize = 256;
// the kernels' MOE_COOP_ACT_SILU
const FUSED_ACT_SILU: i32 = 0;
// 16 beat 32 (10%), 64 and 8 on a 256-expert prefill
const GROUP_ROWS: usize = 16;
// each expert's trellis, suh and svh start this many bytes apart in host memory, past any load the kernels make
const HOST_ALIGN: usize = 256;
// the grouped prefill kernels' rows a group (exl3_dgemv_instance_exl3.cu's GROUP_M)
const GROUPED_KERNEL_ROWS: usize = 16;

// slots grouped by expert into matrices of `m` rows, at most GROUP_ROWS (which bounds the padding to the largest group)
struct SlotGroups {
    m: usize,
    // each group's expert
    experts: Vec<i64>,
    // each group row's slot, the slot count for padding
    rows: Vec<u32>,
    // each slot's group row
    place: Vec<u32>,
}

impl SlotGroups {
    fn of(ids: &[u32]) -> Self {
        Self::of_rows(ids, None)
    }

    // `rows` fixes the group height, else the largest group's up to GROUP_ROWS
    fn of_rows(ids: &[u32], rows: Option<usize>) -> Self {
        let slots = ids.len();
        let mut by_expert = std::collections::BTreeMap::<u32, Vec<u32>>::new();
        for (j, &e) in ids.iter().enumerate() {
            by_expert.entry(e).or_default().push(j as u32);
        }
        let m = by_expert
            .values()
            .map(Vec::len)
            .max()
            .unwrap_or(1)
            .min(GROUP_ROWS);
        let m = rows.unwrap_or(m);
        let groups = by_expert
            .iter()
            .flat_map(|(&e, members)| members.chunks(m).map(move |rows| (e, rows)))
            .collect::<Vec<_>>();
        let (mut rows, mut place) = (vec![slots as u32; groups.len() * m], vec![0u32; slots]);
        for (g, (_, members)) in groups.iter().enumerate() {
            for (r, &j) in members.iter().enumerate() {
                rows[g * m + r] = j;
                place[j as usize] = (g * m + r) as u32;
            }
        }
        Self {
            m,
            experts: groups.iter().map(|&(e, _)| i64::from(e)).collect(),
            rows,
            place,
        }
    }
}

impl Exl3Experts {
    /// `parts` holds each expert's trellis, `suh`, `svh` and codebook, on the device.
    pub fn new_on_device(
        parts: Vec<(Tensor, Tensor, Tensor, Exl3Codebook)>,
        dtype: DType,
    ) -> Result<Self> {
        ffi::ensure_loaded().map_err(inference_tensor::Error::msg)?;
        let Some((first, _, _, codebook)) = parts.first() else {
            inference_tensor::bail!("an EXL3 expert projection with no experts");
        };
        let (dims, codebook) = (first.dims().to_vec(), *codebook);
        let device = first.device().clone();
        let (mut trellis, mut suh, mut svh) = (Vec::new(), Vec::new(), Vec::new());
        for (t, u, v, cb) in parts {
            if t.dims() != dims.as_slice() || cb != codebook {
                inference_tensor::bail!(
                    "EXL3 experts of one projection differ ({:?} {cb:?} against {dims:?} {codebook:?})",
                    t.dims()
                );
            }
            trellis.push(t.to_dtype(DType::I16)?.contiguous()?);
            suh.push(u.to_dtype(DType::F16)?.contiguous()?);
            svh.push(v.to_dtype(DType::F16)?.contiguous()?);
        }
        let mut addresses = Vec::with_capacity(3 * trellis.len());
        for t in &trellis {
            addresses.push(device_address::<i16>(t)?);
        }
        for v in suh.iter().chain(&svh) {
            addresses.push(device_address::<f16>(v)?);
        }
        let tables = Tensor::from_vec(addresses, 3 * trellis.len(), &device)?;
        Ok(Self {
            shape: [dims[0], dims[1], dims[2]],
            experts: trellis.len(),
            device: device.clone(),
            host: None,
            cache: None,
            trellis,
            suh,
            svh,
            tables,
            codebook,
            dtype,
            tuned: AtomicU8::new(0),
            grouped_tuned: AtomicU8::new(0),
            dgemv_ws: dgemv_workspace(&device)?,
        })
    }

    /// `parts` (each expert's trellis, `suh`, `svh` and codebook, read on the host) copied into page-locked host
    /// memory mapped into `device`: the kernels read the experts over the bus, the `slots` most used of them from a
    /// device cache.
    pub fn new_in_host(
        parts: Vec<(Tensor, Tensor, Tensor, Exl3Codebook)>,
        dtype: DType,
        device: &Device,
        slots: usize,
    ) -> Result<Self> {
        ffi::ensure_loaded().map_err(inference_tensor::Error::msg)?;
        let Device::Cuda(dev) = device else {
            inference_tensor::bail!("EXL3 experts in host memory serve a CUDA device");
        };
        let Some((first, _, _, codebook)) = parts.first() else {
            inference_tensor::bail!("an EXL3 expert projection with no experts");
        };
        let (dims, codebook) = (first.dims().to_vec(), *codebook);
        let [tk, tn, words] = <[usize; 3]>::try_from(dims.as_slice())
            .map_err(|_| inference_tensor::Error::msg("an EXL3 trellis is three-dimensional"))?;
        let (k, n) = (tk * TILE, tn * TILE);
        let align = |bytes: usize| bytes.div_ceil(HOST_ALIGN) * HOST_ALIGN;
        let (t_bytes, u_bytes, v_bytes) = (align(tk * tn * words * 2), align(k * 2), align(n * 2));
        let stride = t_bytes + u_bytes + v_bytes;
        // SAFETY: every expert's bytes are written below before any kernel reads them
        let mapped = unsafe {
            dev.cuda_stream()
                .alloc_mapped_host::<u8>(parts.len() * stride)
        }
        .map_err(inference_tensor::Error::wrap)?;
        let host = mapped.mapped_host_ptr().expect("mapped allocation");
        // SAFETY: `host` spans the allocation just made, which nothing else references yet
        let all = unsafe { std::slice::from_raw_parts_mut(host, parts.len() * stride) };
        let stream = dev.cuda_stream();
        let (base, _guard) = mapped.device_ptr(&stream);
        let mut addresses = vec![0i64; 3 * parts.len()];
        let experts = parts.len();
        for (e, (t, u, v, cb)) in parts.into_iter().enumerate() {
            if t.dims() != dims.as_slice() || cb != codebook {
                inference_tensor::bail!(
                    "EXL3 experts of one projection differ ({:?} {cb:?} against {dims:?} {codebook:?})",
                    t.dims()
                );
            }
            let at = e * stride;
            let t = t.to_dtype(DType::I16)?.flatten_all()?.to_vec1::<i16>()?;
            let u = u.to_dtype(DType::F16)?.flatten_all()?.to_vec1::<f16>()?;
            let v = v.to_dtype(DType::F16)?.flatten_all()?.to_vec1::<f16>()?;
            let mut bytes = |x: &[u8], to: usize| all[to..to + x.len()].copy_from_slice(x);
            bytes(bytemuck_i16(&t), at);
            bytes(bytemuck_f16(&u), at + t_bytes);
            bytes(bytemuck_f16(&v), at + t_bytes + u_bytes);
            addresses[e] = (base + at as u64) as i64;
            addresses[experts + e] = (base + (at + t_bytes) as u64) as i64;
            addresses[2 * experts + e] = (base + (at + t_bytes + u_bytes) as u64) as i64;
        }
        drop(_guard);
        let tables = Tensor::from_vec(addresses, 3 * experts, device)?;
        let cache = (slots > 0)
            .then(|| {
                super::host_cache::HostCache::new(
                    dev,
                    base,
                    stride,
                    [0, t_bytes, t_bytes + u_bytes],
                    experts,
                    slots,
                    &tables,
                )
            })
            .transpose()?;
        Ok(Self {
            cache,
            trellis: Vec::new(),
            suh: Vec::new(),
            svh: Vec::new(),
            shape: [tk, tn, words],
            experts,
            device: device.clone(),
            host: Some(mapped),
            tables,
            codebook,
            dtype,
            tuned: AtomicU8::new(0),
            grouped_tuned: AtomicU8::new(0),
            dgemv_ws: dgemv_workspace(device)?,
        })
    }

    fn dims(&self) -> (usize, usize, usize) {
        let [tk, tn, words] = self.shape;
        (tk * 16, tn * 16, words)
    }

    /// A gated SiLU MoE layer's routed experts for a few tokens in exllamav3's two fused launches: `xs` `(tokens,
    /// hidden)`, `ids` and `weights` `(tokens, k)`; the routing-weighted sum per token `(tokens, hidden)`, bf16 for
    /// bf16 `xs`, else f32. None for shapes the kernels do not take.
    pub fn fused_silu_moe(
        gate: &Self,
        up: &Self,
        down: &Self,
        xs: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
    ) -> Result<Option<Tensor>> {
        let Device::Cuda(dev) = xs.device() else {
            return Ok(None);
        };
        let (tokens, topk) = ids.dims2()?;
        let ((hidden, inter, gu_words), (d_in, d_out, d_words)) = (gate.dims(), down.dims());
        let experts = gate.experts;
        if up.dims() != gate.dims()
            || (d_in, d_out) != (inter, hidden)
            || [up, down]
                .iter()
                .any(|p| p.experts != experts || p.codebook != gate.codebook)
        {
            return Ok(None);
        }
        for p in [gate, up, down] {
            if let Some(cache) = &p.cache {
                cache.lock().expect("expert cache poisoned").record(ids)?;
            }
        }
        if tokens > FUSED_MAX_TOKENS {
            if dev.in_cuda_graph_pass() || tokens * topk <= GROUPED_MIN_SLOTS {
                return Ok(None);
            }
            return Self::grouped_silu_moe(gate, up, down, xs, ids, weights).map(Some);
        }
        let slots_max = (FUSED_MAX_TOKENS * topk).min(FUSED_MAX_SLOTS);
        if tokens * topk > slots_max {
            return Ok(None);
        }
        // bf16 x, u32 ids and f32 weights are read as they are
        let (x_bf16, sel_u32, rw_f32) = (
            xs.dtype() == DType::BF16,
            ids.dtype() == DType::U32,
            weights.dtype() == DType::F32,
        );
        let x = if x_bf16 {
            xs.clone()
        } else {
            xs.to_dtype(DType::F16)?
        }
        .contiguous()?;
        let sel = if sel_u32 {
            ids.clone()
        } else {
            ids.to_dtype(DType::I64)?
        }
        .contiguous()?;
        let rw = if rw_f32 {
            weights.clone()
        } else {
            weights.to_dtype(DType::F16)?
        }
        .contiguous()?;
        if tokens <= DGEMV_MAX_ROWS
            && let Some(ys) = Self::dmoe(gate, up, down, &x, &sel, &rw)?
        {
            return Ok(Some(ys));
        }
        // SAFETY: ffi takes plain sizes
        let ctr_len = unsafe {
            ffi::exl3_moe_ctr_len(slots_max as i32, tokens as i32, inter as i32, hidden as i32)
        };
        // the counters reset themselves as the kernels finish; zeroed here, in stream order, for the first
        let ctr = dev.alloc_zeros::<i32>(ctr_len as usize)?;
        // SAFETY: the kernels write every slot's scratch rows before reading them, and every output row
        let (had_g, had_u) = unsafe {
            (
                dev.alloc::<f16>(slots_max * hidden)?,
                dev.alloc::<f16>(slots_max * hidden)?,
            )
        };
        // SAFETY: as above
        let (gu_g, gu_u) = unsafe {
            (
                dev.alloc::<f32>(slots_max * inter)?,
                dev.alloc::<f32>(slots_max * inter)?,
            )
        };
        // SAFETY: as above
        let (act_out, down_out) = unsafe {
            (
                dev.alloc::<f16>(slots_max * inter)?,
                dev.alloc::<f32>(slots_max * hidden)?,
            )
        };
        // SAFETY: as above; one of the two holds the output
        let (out, out_bf) = unsafe {
            (
                dev.alloc::<f32>(if x_bf16 { 0 } else { tokens * hidden })?,
                dev.alloc::<half::bf16>(if x_bf16 { tokens * hidden } else { 0 })?,
            )
        };
        let (x_s, x_l) = x.storage_and_layout();
        let x_o = x_l.start_offset();
        let (s_s, s_l) = sel.storage_and_layout();
        let s_o = s_l.start_offset();
        let (r_s, r_l) = rw.storage_and_layout();
        let r_o = r_l.start_offset();
        let (g_s, g_l) = gate.tables.storage_and_layout();
        let g_o = g_l.start_offset();
        let (u_s, u_l) = up.tables.storage_and_layout();
        let u_o = u_l.start_offset();
        let (d_s, d_l) = down.tables.storage_and_layout();
        let d_o = d_l.start_offset();
        let (
            Storage::Cuda(x_c),
            Storage::Cuda(s_c),
            Storage::Cuda(r_c),
            Storage::Cuda(g_c),
            Storage::Cuda(u_c),
            Storage::Cuda(d_c),
        ) = (&*x_s, &*s_s, &*r_s, &*g_s, &*u_s, &*d_s)
        else {
            inference_tensor::bail!("EXL3 experts' tensors live on CUDA");
        };
        let (x_p, _x) = if x_bf16 {
            slice_ptr(x_c.as_cuda_slice::<half::bf16>()?, x_o)
        } else {
            slice_ptr(x_c.as_cuda_slice::<f16>()?, x_o)
        };
        let (sel_p, _s) = if sel_u32 {
            slice_ptr(s_c.as_cuda_slice::<u32>()?, s_o)
        } else {
            slice_ptr(s_c.as_cuda_slice::<i64>()?, s_o)
        };
        let (rw_p, _r) = if rw_f32 {
            slice_ptr(r_c.as_cuda_slice::<f32>()?, r_o)
        } else {
            slice_ptr(r_c.as_cuda_slice::<f16>()?, r_o)
        };
        let (g_p, _g) = slice_ptr(g_c.as_cuda_slice::<i64>()?, g_o);
        let (u_p, _u) = slice_ptr(u_c.as_cuda_slice::<i64>()?, u_o);
        let (d_p, _d) = slice_ptr(d_c.as_cuda_slice::<i64>()?, d_o);
        let (had_g_p, _hg) = slice_ptr(&had_g, 0);
        let (had_u_p, _hu) = slice_ptr(&had_u, 0);
        let (gu_g_p, _gg) = slice_ptr(&gu_g, 0);
        let (gu_u_p, _gu) = slice_ptr(&gu_u, 0);
        let (act_p, _a) = slice_ptr(&act_out, 0);
        let (down_p, _do) = slice_ptr(&down_out, 0);
        let (ctr_p, _c) = slice_ptr(&ctr, 0);
        let (out_p, _o) = if x_bf16 {
            slice_ptr(&out_bf, 0)
        } else {
            slice_ptr(&out, 0)
        };
        let args = ffi::Exl3MoeArgs {
            x: x_p as *const c_void,
            sel: sel_p as *const c_void,
            rw: rw_p as *const c_void,
            gate_tables: g_p as *const i64,
            up_tables: u_p as *const i64,
            down_tables: d_p as *const i64,
            had_g: had_g_p as *mut f16,
            had_u: had_u_p as *mut f16,
            gu_g: gu_g_p as *mut f32,
            gu_u: gu_u_p as *mut f32,
            act_out: act_p as *mut f16,
            d_out: down_p as *mut f32,
            ctr: ctr_p as *mut i32,
            out: out_p as *mut c_void,
            bsz: tokens as i32,
            topk: topk as i32,
            hidden: hidden as i32,
            inter: inter as i32,
            experts: experts as i32,
            act: FUSED_ACT_SILU,
            gate_up_words: gu_words as i32,
            down_words: d_words as i32,
            cb: gate.codebook as i32,
            slots_max: slots_max as i32,
            x_bf16,
            sel_u32,
            rw_f32,
            out_bf16: x_bf16,
        };
        // SAFETY: every pointer is a live device buffer above, sized as the kernels read them, and the tables
        // address the three layers' own tensors
        let ran = unsafe { ffi::launch_exl3_moe(&args, dev.cuda_stream().cu_stream()) };
        drop((_x, _s, _r, _g, _u, _d, _hg, _hu, _gg, _gu, _a, _do, _c, _o));
        drop((x_s, s_s, r_s, g_s, u_s, d_s));
        if ran < 0 {
            return Ok(None);
        }
        let storage = if x_bf16 {
            CudaStorage::wrap_cuda_slice(out_bf, dev.clone())
        } else {
            CudaStorage::wrap_cuda_slice(out, dev.clone())
        };
        Ok(Some(Tensor::from((
            Storage::Cuda(storage),
            Shape::from((tokens, hidden)),
        ))))
    }

    // up to DGEMV_MAX_ROWS tokens' experts through the decode kernels: `x` (tokens x hidden, f16 or bf16), `sel` and
    // `rw` (tokens x topk; u32 or i64, f32 or f16), out `(tokens, hidden)` bf16 for bf16 `x`, else f32; None where they
    // do not run
    fn dmoe(
        gate: &Self,
        up: &Self,
        down: &Self,
        x: &Tensor,
        sel: &Tensor,
        rw: &Tensor,
    ) -> Result<Option<Tensor>> {
        let (Device::Cuda(dev), Some(ws)) = (x.device(), &gate.dgemv_ws) else {
            return Ok(None);
        };
        let ((hidden, inter, gu_words), (_, _, d_words)) = (gate.dims(), down.dims());
        let (tokens, topk) = sel.dims2()?;
        let x_bf16 = x.dtype() == DType::BF16;
        let out = if x_bf16 { DType::BF16 } else { DType::F32 };
        let (x_s, x_l) = x.storage_and_layout();
        let (s_s, s_l) = sel.storage_and_layout();
        let (r_s, r_l) = rw.storage_and_layout();
        let (g_s, g_l) = gate.tables.storage_and_layout();
        let (u_s, u_l) = up.tables.storage_and_layout();
        let (d_s, d_l) = down.tables.storage_and_layout();
        let (w_s, w_l) = ws.storage_and_layout();
        let (
            Storage::Cuda(x_c),
            Storage::Cuda(s_c),
            Storage::Cuda(r_c),
            Storage::Cuda(g_c),
            Storage::Cuda(u_c),
            Storage::Cuda(d_c),
            Storage::Cuda(w_c),
        ) = (&*x_s, &*s_s, &*r_s, &*g_s, &*u_s, &*d_s, &*w_s)
        else {
            inference_tensor::bail!("EXL3 experts' tensors live on CUDA");
        };
        let (xp, _x) = if x_bf16 {
            slice_ptr(x_c.as_cuda_slice::<half::bf16>()?, x_l.start_offset())
        } else {
            slice_ptr(x_c.as_cuda_slice::<f16>()?, x_l.start_offset())
        };
        let sel_u32 = sel.dtype() == DType::U32;
        let (sp, _s) = if sel_u32 {
            slice_ptr(s_c.as_cuda_slice::<u32>()?, s_l.start_offset())
        } else {
            slice_ptr(s_c.as_cuda_slice::<i64>()?, s_l.start_offset())
        };
        let rw_f32 = rw.dtype() == DType::F32;
        let (rp, _r) = if rw_f32 {
            slice_ptr(r_c.as_cuda_slice::<f32>()?, r_l.start_offset())
        } else {
            slice_ptr(r_c.as_cuda_slice::<f16>()?, r_l.start_offset())
        };
        let (gp, _g) = slice_ptr(g_c.as_cuda_slice::<i64>()?, g_l.start_offset());
        let (up_, _u) = slice_ptr(u_c.as_cuda_slice::<i64>()?, u_l.start_offset());
        let (dp, _d) = slice_ptr(d_c.as_cuda_slice::<i64>()?, d_l.start_offset());
        let (wp, _w) = slice_ptr(w_c.as_cuda_slice::<f32>()?, w_l.start_offset());
        // SAFETY: the kernels write every output
        let (y, yp) = unsafe { dgemv_output(dev, out, tokens * hidden)? };
        // SAFETY: the pointers are the live device buffers above (x hidden, sel and rw topk, the tables 3 x experts
        // addresses of the layers' own tensors, the stream's workspace, out hidden), all on this device's stream
        let ran = unsafe {
            ffi::launch_exl3_dmoe(
                xp as *const c_void,
                x_bf16,
                tokens as i32,
                sp as *const c_void,
                sel_u32,
                rp as *const c_void,
                rw_f32,
                gp as *const i64,
                up_ as *const i64,
                dp as *const i64,
                gate.experts as i32,
                topk as i32,
                hidden as i32,
                inter as i32,
                gu_words as i32,
                d_words as i32,
                gate.codebook as i32,
                wp as *mut f32,
                DGEMV_WS_FLOATS as i64,
                yp as *mut c_void,
                dgemv_out_kind(out),
                dev.cuda_stream().cu_stream(),
            )
        };
        drop((_x, _s, _r, _g, _u, _d, _w));
        if ran < 0 {
            return Ok(None);
        }
        Ok(Some(Tensor::from((
            Storage::Cuda(y),
            Shape::from((tokens, hidden)),
        ))))
    }

    // `x` (`slots x m x in`, f16, contiguous) times the experts `ids` (`slots`, i64) names, as f32 `slots x m x out`;
    // `tuned` records the buckets that have launched outside a capture
    fn indexed_matmul(
        &self,
        x: &Tensor,
        ids: &Tensor,
        m: usize,
        tuned: &AtomicU8,
    ) -> Result<Tensor> {
        let Device::Cuda(dev) = x.device() else {
            inference_tensor::bail!("EXL3 experts multiply on CUDA");
        };
        let (k, n, words) = self.dims();
        let (slots, experts) = (ids.dim(0)?, self.experts);
        let (x_s, x_l) = x.storage_and_layout();
        let (i_s, i_l) = ids.storage_and_layout();
        let (t_s, t_l) = self.tables.storage_and_layout();
        let (Storage::Cuda(x_c), Storage::Cuda(i_c), Storage::Cuda(t_c)) = (&*x_s, &*i_s, &*t_s)
        else {
            inference_tensor::bail!("EXL3 experts' tensors live on CUDA");
        };
        // SAFETY: the kernel writes each slot's rotated input before reading it, and every slot's output
        let a_had = unsafe { dev.alloc::<f16>(slots * m * k)? };
        // SAFETY: as above
        let out = unsafe { dev.alloc::<f32>(slots * m * n)? };
        let (a, _a) = slice_ptr(x_c.as_cuda_slice::<f16>()?, x_l.start_offset());
        let (idx, _i) = slice_ptr(i_c.as_cuda_slice::<i64>()?, i_l.start_offset());
        let tables = t_c.as_cuda_slice::<i64>()?;
        let (b_list, _b) = slice_ptr(tables, t_l.start_offset());
        let (suh_list, _u) = slice_ptr(tables, t_l.start_offset() + experts);
        let (svh_list, _v) = slice_ptr(tables, t_l.start_offset() + 2 * experts);
        let (had, _h) = slice_ptr(&a_had, 0);
        let (c, _c) = slice_ptr(&out, 0);
        let bucket = 1u8 << tune_bucket(if m == 1 { slots } else { m });
        // a first launch may time candidates (synchronizing, allocating), which no other thread's capture may see
        let scope = (tuned.load(Ordering::Relaxed) & bucket == 0)
            .then(inference_tensor::cuda_backend::context_wide_scope)
            .flatten();
        // SAFETY: the pointers are the live device buffers above (A slots x m x k, the address tables 3 x experts, the
        // indices slots, the scratch slots x m x k, C slots x m x n f32), and the tables address this layer's own
        // tensors
        let ran = unsafe {
            ffi::launch_exl3_mgemm(
                a as *const f16,
                b_list as *const u64,
                c as *mut std::ffi::c_void,
                m as i32,
                k as i32,
                n as i32,
                words as i32,
                self.codebook as i32,
                true,
                suh_list as *const u64,
                had as *mut f16,
                svh_list as *const u64,
                idx as *const i64,
                slots as i32,
                dev.cuda_stream().cu_stream(),
            )
        };
        if ran < 0 {
            inference_tensor::bail!(
                "no EXL3 kernel fits {slots} experts' {k} -> {n} at {words} words a tile"
            );
        }
        if scope.is_some() {
            tuned.fetch_or(bucket, Ordering::Relaxed);
        }
        drop((scope, _a, _i, _b, _u, _v, _h, _c));
        Ok(Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
            Shape::from((slots * m, n)),
        )))
    }

    // as one row a slot, the slots grouped by expert into multi-row matrices, so each expert's weights are read once a
    // group (reads the indices on the host)
    fn grouped_matmul(&self, x: &Tensor, ids: &[u32]) -> Result<Tensor> {
        let slots = ids.len();
        let groups = SlotGroups::of(ids);
        let padded = Tensor::cat(&[x, &x.narrow(0, 0, 1)?.zeros_like()?], 0)?
            .index_select(
                &Tensor::from_vec(groups.rows, groups.experts.len() * groups.m, x.device())?,
                0,
            )?
            .contiguous()?;
        let experts = Tensor::from_vec(groups.experts.clone(), groups.experts.len(), x.device())?;
        self.indexed_matmul(&padded, &experts, groups.m, &self.grouped_tuned)?
            .index_select(&Tensor::from_vec(groups.place, slots, x.device())?, 0)
    }

    // `groups` (GROUPED_KERNEL_ROWS rows each) through our grouped kernels: each group row's output (`groups x rows x
    // hidden`, f32); None for rates they do not take
    fn grouped_kernels(
        gate: &Self,
        up: &Self,
        down: &Self,
        xs: &Tensor,
        groups: &SlotGroups,
        tokens: usize,
    ) -> Result<Option<Tensor>> {
        let Device::Cuda(dev) = xs.device() else {
            return Ok(None);
        };
        let ((hidden, inter, gu_words), (_, _, d_words)) = (gate.dims(), down.dims());
        let count = groups.experts.len();
        let rows = count * GROUPED_KERNEL_ROWS;
        let topk = groups.place.len() / tokens;
        let row_token = groups
            .rows
            .iter()
            .map(|&j| {
                if j as usize == groups.place.len() {
                    tokens as u32
                } else {
                    j / topk as u32
                }
            })
            .collect::<Vec<_>>();
        let row_token = Tensor::from_vec(row_token, rows, xs.device())?;
        let group_expert = Tensor::from_vec(groups.experts.clone(), count, xs.device())?;
        let x_bf16 = xs.dtype() == DType::BF16;
        let x = if x_bf16 {
            xs.contiguous()?
        } else {
            xs.to_dtype(DType::F16)?.contiguous()?
        };
        let (x_s, x_l) = x.storage_and_layout();
        let (r_s, r_l) = row_token.storage_and_layout();
        let (e_s, e_l) = group_expert.storage_and_layout();
        let (g_s, g_l) = gate.tables.storage_and_layout();
        let (u_s, u_l) = up.tables.storage_and_layout();
        let (d_s, d_l) = down.tables.storage_and_layout();
        let (
            Storage::Cuda(x_c),
            Storage::Cuda(r_c),
            Storage::Cuda(e_c),
            Storage::Cuda(g_c),
            Storage::Cuda(u_c),
            Storage::Cuda(d_c),
        ) = (&*x_s, &*r_s, &*e_s, &*g_s, &*u_s, &*d_s)
        else {
            inference_tensor::bail!("EXL3 experts' tensors live on CUDA");
        };
        let (xp, _x) = if x_bf16 {
            slice_ptr(x_c.as_cuda_slice::<half::bf16>()?, x_l.start_offset())
        } else {
            slice_ptr(x_c.as_cuda_slice::<f16>()?, x_l.start_offset())
        };
        let (rp, _r) = slice_ptr(r_c.as_cuda_slice::<u32>()?, r_l.start_offset());
        let (ep, _e) = slice_ptr(e_c.as_cuda_slice::<i64>()?, e_l.start_offset());
        let (gp, _g) = slice_ptr(g_c.as_cuda_slice::<i64>()?, g_l.start_offset());
        let (upp, _u) = slice_ptr(u_c.as_cuda_slice::<i64>()?, u_l.start_offset());
        let (dp, _d) = slice_ptr(d_c.as_cuda_slice::<i64>()?, d_l.start_offset());
        // SAFETY: the kernels write every element of both before reading it
        let (act, out) = unsafe {
            (
                dev.alloc::<f16>(rows * inter)?,
                dev.alloc::<f32>(rows * hidden)?,
            )
        };
        let (ap, _a) = slice_ptr(&act, 0);
        let (op, _o) = slice_ptr(&out, 0);
        // SAFETY: the pointers span their buffers (x tokens x hidden, row_token rows, group_expert count, the tables 3 x
        // experts each, act rows x inter, out rows x hidden), and the tables address these layers' own tensors
        let ran = unsafe {
            ffi::launch_exl3_grouped_moe(
                xp as *const c_void,
                x_bf16,
                rp as *const u32,
                ep as *const i64,
                count as i32,
                tokens as i32,
                gp as *const i64,
                upp as *const i64,
                dp as *const i64,
                gate.experts as i32,
                hidden as i32,
                inter as i32,
                gu_words as i32,
                d_words as i32,
                gate.codebook as i32,
                ap as *mut f16,
                op as *mut f32,
                dev.cuda_stream().cu_stream(),
            )
        };
        drop((_x, _r, _e, _g, _u, _d, _a, _o));
        drop(act);
        if ran < 0 {
            return Ok(None);
        }
        Ok(Some(Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
            Shape::from((rows, hidden)),
        ))))
    }

    // a prompt's routed experts, grouped by expert once for all three projections: each group's token rows gathered
    // from `xs`, gate and up, the activation and down in the grouped layout, and each slot weighted back into its token
    fn grouped_silu_moe(
        gate: &Self,
        up: &Self,
        down: &Self,
        xs: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
    ) -> Result<Tensor> {
        let (tokens, topk) = ids.dims2()?;
        let hidden = gate.dims().0;
        let device = xs.device();
        let groups = SlotGroups::of_rows(
            &ids.to_dtype(DType::U32)?.flatten_all()?.to_vec1::<u32>()?,
            Some(GROUPED_KERNEL_ROWS),
        );
        let slots = tokens * topk;
        if let Some(rows) = Self::grouped_kernels(gate, up, down, xs, &groups, tokens)? {
            let ys = rows
                .index_select(&Tensor::from_vec(groups.place, slots, device)?, 0)?
                .reshape((tokens, topk, hidden))?
                .broadcast_mul(&weights.to_dtype(DType::F32)?.unsqueeze(2)?)?
                .sum(1)?;
            return if xs.dtype() == DType::BF16 {
                ys.to_dtype(DType::BF16)
            } else {
                Ok(ys)
            };
        }
        // padding rows read the zero row appended past the tokens
        let token_rows = groups
            .rows
            .iter()
            .map(|&j| {
                if j as usize == slots {
                    tokens as u32
                } else {
                    j / topk as u32
                }
            })
            .collect::<Vec<_>>();
        let rows = token_rows.len();
        let x = Tensor::cat(
            &[
                &xs.to_dtype(DType::F16)?,
                &Tensor::zeros((1, hidden), DType::F16, device)?,
            ],
            0,
        )?
        .index_select(&Tensor::from_vec(token_rows, rows, device)?, 0)?
        .contiguous()?;
        let experts = Tensor::from_vec(groups.experts.clone(), groups.experts.len(), device)?;
        let g = gate.indexed_matmul(&x, &experts, groups.m, &gate.grouped_tuned)?;
        let u = up.indexed_matmul(&x, &experts, groups.m, &up.grouped_tuned)?;
        let act = (inference_tensor::nn::ops::silu(&g)? * u)?
            .to_dtype(DType::F16)?
            .contiguous()?;
        let ys = down
            .indexed_matmul(&act, &experts, groups.m, &down.grouped_tuned)?
            .index_select(&Tensor::from_vec(groups.place, slots, device)?, 0)?
            .reshape((tokens, topk, hidden))?
            .broadcast_mul(&weights.to_dtype(DType::F32)?.unsqueeze(2)?)?
            .sum(1)?;
        if xs.dtype() == DType::BF16 {
            ys.to_dtype(DType::BF16)
        } else {
            Ok(ys)
        }
    }

    fn dense(&self, device: &Device) -> Result<Tensor> {
        if self.host.is_some() {
            inference_tensor::bail!("EXL3 experts kept in host memory have no dense form");
        }
        let weights = (0..self.trellis.len())
            .map(|e| {
                dense_weight(
                    &self.trellis[e],
                    &self.suh[e],
                    &self.svh[e],
                    self.codebook,
                    self.dtype,
                    device,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::stack(&weights, 0)
    }
}

fn bytemuck_i16(x: &[i16]) -> &[u8] {
    // SAFETY: i16 has no padding and u8 no alignment, so its bytes are a valid u8 slice of twice the length
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), std::mem::size_of_val(x)) }
}

fn bytemuck_f16(x: &[f16]) -> &[u8] {
    // SAFETY: as above, for f16
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), std::mem::size_of_val(x)) }
}

fn device_address<
    T: inference_tensor::cuda_backend::CudaDType + inference_tensor::cuda::cudarc::driver::DeviceRepr,
>(
    t: &Tensor,
) -> Result<i64> {
    let (s, l) = t.storage_and_layout();
    let Storage::Cuda(c) = &*s else {
        inference_tensor::bail!("an EXL3 expert's tensor lives on CUDA");
    };
    let (ptr, _guard) = slice_ptr(c.as_cuda_slice::<T>()?, l.start_offset());
    Ok(ptr as i64)
}

impl QuantMethod for Exl3Experts {
    fn exl3_experts(&self) -> Option<&Exl3Experts> {
        Some(self)
    }

    fn new(_: QuantMethodConfig) -> Result<Self> {
        inference_tensor::bail!(
            "EXL3 experts are built from their checkpoint tensors, by exl3::experts_b"
        )
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        self.dense(&self.device)
    }

    fn forward_raw(&self, _: &Tensor) -> Result<Tensor> {
        inference_tensor::bail!("EXL3 experts multiply through gather_forward")
    }

    // `a` is `(tokens, 1 or k, in)`, `indices` `(tokens, k)`; the result `(tokens, k, out)`
    fn gather_forward_raw(&self, a: &Tensor, indices: &Tensor) -> Result<Tensor> {
        let (tokens, per_token) = indices.dims2()?;
        let (k, n, _) = self.dims();
        let x = a
            .broadcast_as((tokens, per_token, k))?
            .reshape((tokens * per_token, k))?
            .to_dtype(DType::F16)?
            .contiguous()?;
        let Device::Cuda(dev) = a.device() else {
            inference_tensor::bail!("EXL3 experts multiply on CUDA");
        };
        // grouping reads the ids on the host, which a captured graph cannot
        let y = if tokens * per_token > GROUPED_MIN_SLOTS && !dev.in_cuda_graph_pass() {
            self.grouped_matmul(&x, &indices.to_dtype(DType::U32)?.flatten_all()?.to_vec1()?)?
        } else {
            let ids = indices
                .to_dtype(DType::I64)?
                .reshape(tokens * per_token)?
                .contiguous()?;
            self.indexed_matmul(&x, &ids, 1, &self.tuned)?
        };
        y.to_dtype(a.dtype())?.reshape((tokens, per_token, n))
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        inference_tensor::bail!("EXL3 experts do not take weight deltas")
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (self.dtype, self.device.clone())
    }

    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        let (k, n, _) = self.dims();
        Ok(plan_weight_isq(
            self.dtype,
            self.device.clone(),
            vec![self.experts, n, k],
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
        if dtype.is_none() && device.is_cuda() {
            if device.same_device(&self.device) {
                return Ok(self);
            }
            let parts = (0..self.trellis.len())
                .map(|e| {
                    Ok((
                        self.trellis[e].to_device(&device)?,
                        self.suh[e].to_device(&device)?,
                        self.svh[e].to_device(&device)?,
                        self.codebook,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            return Ok(Arc::new(Self::new_on_device(parts, self.dtype)?));
        }
        Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
            inference_tensor::nn::Linear::new(self.dense(&Device::Cpu)?, None),
        ))?)
        .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }
}

// UQFF has no EXL3 form; an ISQ'd copy serializes as its new type
impl QuantizedSerde for Exl3Experts {
    fn name(&self) -> &'static str {
        "exl3-experts"
    }
}

#[cfg(test)]
mod tests {
    use inference_tensor::{DType, Device, Result, Tensor};

    use super::{Exl3Experts, Exl3Layer};
    use crate::QuantMethod;
    use crate::exl3::{Exl3Codebook, dense_weight};

    // of the largest output: f16 accumulation measures 3.4e-4 .. 8e-4
    const F16_BOUND: f32 = 2e-3;
    // the int8 prefill (mul1 at 2 to 4 bpw past RECON_MIN_ROWS): int8 weights and one activation scale a row
    const INT8_PREFILL_BOUND: f32 = 0.02;
    const BF16_BOUND: f32 = 6e-3;

    fn lcg(n: usize, seed: u32) -> Vec<u32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                s
            })
            .collect()
    }

    // a random `(k / 16, n / 16, words)` trellis with random signed `suh` and `svh` (f16), on the CPU
    fn random_linear(
        k: usize,
        n: usize,
        words: usize,
        seed: u32,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let trellis = lcg(k * n / 256 * words, seed)
            .iter()
            .map(|s| (s >> 16) as u16 as i16)
            .collect::<Vec<_>>();
        let trellis = Tensor::from_vec(trellis, (k / 16, n / 16, words), &Device::Cpu)?;
        let scale = |len: usize, seed: u32| {
            let v = lcg(len, seed)
                .iter()
                .map(|s| if s >> 31 == 0 { 0.05f32 } else { -0.05 } * (1.0 + (s >> 8 & 0xff) as f32 / 512.0))
                .collect::<Vec<_>>();
            Tensor::from_vec(v, len, &Device::Cpu)?.to_dtype(DType::F16)
        };
        Ok((trellis, scale(k, seed + 10)?, scale(n, seed + 20)?))
    }

    fn random_rows(m: usize, k: usize, seed: u32) -> Result<Tensor> {
        let x = lcg(m * k, seed)
            .iter()
            .map(|s| (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5)
            .collect::<Vec<_>>();
        Tensor::from_vec(x, (m, k), &Device::Cpu)?
            .to_dtype(DType::F16)?
            .to_dtype(DType::F32)
    }

    fn relative_error(actual: &Tensor, expected: &Tensor) -> Result<f32> {
        let actual = actual.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        let err = (&actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        Ok(err / expected.abs()?.max_all()?.to_scalar::<f32>()?)
    }

    // the kernels against the CPU reconstruction: random trellises (every codebook, a half-integer rate), random
    // signed scales, one and two rows (the decode GEMV), 32 (the GEMM) and 200 (the reconstruction through cuBLAS:
    // int8 tensor cores for mul1 at 2 to 4 bpw, f16 for the rest)
    #[test]
    fn the_kernels_match_the_reconstructed_weight() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let (k, n) = (512, 512);
        let mut ratios = Vec::new();
        let mut failed = false;
        for (words, codebook, seed) in [
            (48, Exl3Codebook::ThreeInst, 1),
            (64, Exl3Codebook::Mcg, 2),
            (32, Exl3Codebook::Mul1, 3),
            (40, Exl3Codebook::Mul1, 4),
        ] {
            let (trellis, suh, svh) = random_linear(k, n, words, seed)?;
            let weight = dense_weight(&trellis, &suh, &svh, codebook, DType::F32, &Device::Cpu)?;
            let layer = Exl3Layer::new_on_device(
                trellis.to_device(&device)?,
                suh.to_device(&device)?,
                svh.to_device(&device)?,
                codebook,
                None,
                DType::F16,
            )?;
            for m in [1, 2, 32, 200] {
                let x = random_rows(m, k, seed + 30)?;
                let expected = x.matmul(&weight.t()?)?;
                let actual = layer.forward_raw(&x.to_dtype(DType::F16)?.to_device(&device)?)?;
                let ratio = relative_error(&actual, &expected)?;
                ratios.push(format!("{codebook:?} {words} m {m}: {ratio}"));
                let int8 =
                    codebook == Exl3Codebook::Mul1 && words % 16 == 0 && m >= super::RECON_MIN_ROWS;
                failed |= ratio > if int8 { INT8_PREFILL_BOUND } else { F16_BOUND };
            }
        }
        assert!(!failed, "{ratios:?}");
        Ok(())
    }

    // the decode GEMV's tile kernel (matrices past TILE_MIN_WEIGHTS, 2 to 4 bpw) at one and eight rows, against the
    // trellis GEMM's rows of the same input
    #[test]
    fn the_tile_gemv_matches_the_gemm() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        const GEMM_ROWS: usize = 32;
        let (k, n) = (2048, 16384);
        let mut ratios = Vec::new();
        for (words, codebook, seed) in [
            (32, Exl3Codebook::Mul1, 11),
            (48, Exl3Codebook::ThreeInst, 12),
            (64, Exl3Codebook::Mcg, 13),
        ] {
            let (t, u, v) = random_linear(k, n, words, seed)?;
            let layer = Exl3Layer::new_on_device(
                t.to_device(&device)?,
                u.to_device(&device)?,
                v.to_device(&device)?,
                codebook,
                None,
                DType::F16,
            )?;
            let x = random_rows(GEMM_ROWS, k, seed + 30)?
                .to_dtype(DType::F16)?
                .to_device(&device)?;
            let gemm = layer
                .forward_raw(&x)?
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?;
            for m in [1, 8] {
                let actual = layer.forward_raw(&x.narrow(0, 0, m)?)?;
                ratios.push((
                    codebook,
                    words,
                    m,
                    relative_error(&actual, &gemm.narrow(0, 0, m)?)?,
                ));
            }
        }
        assert!(ratios.iter().all(|r| r.3 < F16_BOUND), "{ratios:?}");
        Ok(())
    }

    // the experts against each slot's own reconstructed expert: shared rows (gate and up take one row per token) and
    // a row per slot (down), with repeated experts, at one and twelve tokens (the indexed kernel), forty and two hundred (grouped, then split past GROUP_ROWS)
    #[test]
    fn experts_match_their_reconstructed_weights() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let (experts, per_token, k, n, words) = (6, 2, 256, 384, 48);
        let parts = (0..experts)
            .map(|e| random_linear(k, n, words, 100 + e as u32))
            .collect::<Result<Vec<_>>>()?;
        let weights = parts
            .iter()
            .map(|(t, u, v)| {
                dense_weight(t, u, v, Exl3Codebook::ThreeInst, DType::F32, &Device::Cpu)
            })
            .collect::<Result<Vec<_>>>()?;
        let layer = Exl3Experts::new_on_device(
            parts
                .iter()
                .map(|(t, u, v)| {
                    Ok((
                        t.to_device(&device)?,
                        u.to_device(&device)?,
                        v.to_device(&device)?,
                        Exl3Codebook::ThreeInst,
                    ))
                })
                .collect::<Result<Vec<_>>>()?,
            DType::F32,
        )?;
        let mut ratios = Vec::new();
        for tokens in [1, 12, 40, 200] {
            let ids = (0..tokens * per_token)
                .map(|j| ((j * 5 + j / 3) % experts) as u32)
                .collect::<Vec<_>>();
            for shared in [true, false] {
                let rows = random_rows(tokens * if shared { 1 } else { per_token }, k, 7)?;
                let expected = (0..tokens * per_token)
                    .map(|j| {
                        let row = if shared { j / per_token } else { j };
                        rows.narrow(0, row, 1)?
                            .matmul(&weights[ids[j] as usize].t()?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let expected = Tensor::cat(&expected, 0)?.reshape((tokens, per_token, n))?;
                let a = rows.reshape((tokens, if shared { 1 } else { per_token }, k))?;
                let indices = Tensor::from_vec(ids.clone(), (tokens, per_token), &device)?;
                let actual = layer.gather_forward(&a.to_device(&device)?, &indices)?;
                ratios.push((tokens, shared, relative_error(&actual, &expected)?));
            }
        }
        assert!(ratios.iter().all(|r| r.2 < F16_BOUND), "{ratios:?}");
        Ok(())
    }

    // 3 tokens, and enough that experts outside of a graph multiply grouped, warmed up, captured and replayed
    #[test]
    fn captured_experts_replay_other_ids() -> Result<()> {
        use crate::gather_graph_tests::replays_match;
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let (experts, hidden, inter) = (5, 256, 384);
        let projection = |k: usize, n: usize, seed: u32| -> Result<Exl3Experts> {
            let parts = (0..experts).map(|e| {
                let (t, u, v) = random_linear(k, n, 48, seed + 7 * e)?;
                let [t, u, v] = [t, u, v].map(|part| part.to_device(&device));
                Ok((t?, u?, v?, Exl3Codebook::ThreeInst))
            });
            Exl3Experts::new_on_device(parts.collect::<Result<Vec<_>>>()?, DType::BF16)
        };
        for tokens in [3, 40] {
            // each its own, as a kernel's first launch at a size times it
            let [gate, up] = [200, 300].map(|seed| projection(hidden, inter, seed));
            let (gate, up, down) = (gate?, up?, projection(inter, hidden, 400)?);
            // first, as plain gathers would upload the parameters its capture needs
            replays_match("fused", &device, [tokens, hidden], &|x, ids| {
                let weights = Tensor::ones(ids.dims(), DType::F32, &device)?;
                let xs = x.squeeze(1)?;
                match Exl3Experts::fused_silu_moe(&gate, &up, &down, &xs, ids, &weights)? {
                    Some(ys) => ys.to_dtype(DType::F32),
                    None => {
                        let h = gate.gather_forward(x, ids)?.silu()?;
                        let h = (h * up.gather_forward(x, ids)?)?;
                        down.gather_forward(&h, ids)?
                            .to_dtype(DType::F32)?
                            .broadcast_mul(&weights.unsqueeze(2)?)?
                            .sum(1)
                    }
                }
            })?;
        }
        for tokens in [3, 48] {
            let gate = projection(hidden, inter, 200)?;
            replays_match("gather", &device, [tokens, hidden], &|x, ids| {
                gate.gather_forward(x, ids)
            })?;
        }
        Ok(())
    }

    // the fused MoE against the dense layer it computes: per token, the routing-weighted sum over its experts of
    // down(silu(gate(x)) * up(x)), gate and up at one rate and down at another, at one token, five, and a hundred
    // (grouped by expert, groups split past GROUP_ROWS)
    #[test]
    fn the_fused_moe_matches_its_dense_layer() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let (experts, topk, hidden, inter) = (6, 2, 256, 384);
        let projection =
            |k: usize, n: usize, words: usize, seed: u32| -> Result<(Exl3Experts, Vec<Tensor>)> {
                let parts = (0..experts)
                    .map(|e| random_linear(k, n, words, seed + 7 * e as u32))
                    .collect::<Result<Vec<_>>>()?;
                let dense = parts
                    .iter()
                    .map(|(t, u, v)| {
                        dense_weight(t, u, v, Exl3Codebook::ThreeInst, DType::F32, &Device::Cpu)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let layer = Exl3Experts::new_on_device(
                    parts
                        .iter()
                        .map(|(t, u, v)| {
                            Ok((
                                t.to_device(&device)?,
                                u.to_device(&device)?,
                                v.to_device(&device)?,
                                Exl3Codebook::ThreeInst,
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?,
                    DType::F32,
                )?;
                Ok((layer, dense))
            };
        let (gate, gate_w) = projection(hidden, inter, 48, 200)?;
        let (up, up_w) = projection(hidden, inter, 48, 300)?;
        let (down, down_w) = projection(inter, hidden, 64, 400)?;
        let mut ratios = Vec::new();
        for tokens in [1, 5, 100] {
            let xs = random_rows(tokens, hidden, 9)?;
            let ids = (0..tokens * topk)
                .map(|j| ((j * 5 + 1) % experts) as u32)
                .collect::<Vec<_>>();
            let weights = (0..tokens * topk)
                .map(|j| 0.25 + 0.5 * (j % topk) as f32)
                .collect::<Vec<_>>();
            let mut expected = Vec::new();
            for t in 0..tokens {
                let x = xs.narrow(0, t, 1)?;
                let mut sum = Tensor::zeros((1, hidden), DType::F32, &Device::Cpu)?;
                for j in t * topk..(t + 1) * topk {
                    let e = ids[j] as usize;
                    let h = (x.matmul(&gate_w[e].t()?)?.silu()? * x.matmul(&up_w[e].t()?)?)?;
                    sum = (sum + (h.matmul(&down_w[e].t()?)? * f64::from(weights[j]))?)?;
                }
                expected.push(sum);
            }
            let expected = Tensor::cat(&expected, 0)?;
            let actual = Exl3Experts::fused_silu_moe(
                &gate,
                &up,
                &down,
                &xs.to_device(&device)?,
                &Tensor::from_vec(ids, (tokens, topk), &device)?,
                &Tensor::from_vec(weights, (tokens, topk), &device)?,
            )?
            .expect("the fused kernels take these shapes");
            ratios.push((tokens, relative_error(&actual, &expected)?));
        }
        assert!(ratios.iter().all(|r| r.1 < F16_BOUND), "{ratios:?}");
        Ok(())
    }

    // a speculative verify's few rows through the decode GEMV and the MoE decode kernels: each row the bits it gets
    // alone (2 to 8 bpw, every codebook; the experts at five tokens, one at a time)
    #[test]
    fn a_few_rows_get_each_rows_own_bits() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let bits =
            |t: &Tensor| -> Result<Vec<Vec<f32>>> { t.to_dtype(DType::F32)?.to_vec2::<f32>() };
        let (k, n, rows) = (1024, 384, 5);
        for (words, codebook, seed) in [
            (32, Exl3Codebook::ThreeInst, 61),
            (48, Exl3Codebook::Mcg, 62),
            (64, Exl3Codebook::Mul1, 63),
            (96, Exl3Codebook::ThreeInst, 64),
        ] {
            let (trellis, suh, svh) = random_linear(k, n, words, seed)?;
            let layer = Exl3Layer::new_on_device(
                trellis.to_device(&device)?,
                suh.to_device(&device)?,
                svh.to_device(&device)?,
                codebook,
                None,
                DType::BF16,
            )?;
            let x = random_rows(rows, k, seed + 30)?
                .to_dtype(DType::BF16)?
                .to_device(&device)?;
            let together = bits(&layer.forward_raw(&x)?)?;
            for (r, row) in together.iter().enumerate() {
                let alone = bits(&layer.forward_raw(&x.narrow(0, r, 1)?)?)?;
                assert_eq!(row, &alone[0], "{codebook:?} {words}: row {r}");
            }
        }

        let (experts, topk, hidden, inter, tokens) = (6, 2, 256, 384, 5);
        let projection = |k: usize, n: usize, words: usize, seed: u32| -> Result<Exl3Experts> {
            let parts = (0..experts)
                .map(|e| {
                    let (t, u, v) = random_linear(k, n, words, seed + 7 * e as u32)?;
                    Ok((
                        t.to_device(&device)?,
                        u.to_device(&device)?,
                        v.to_device(&device)?,
                        Exl3Codebook::Mul1,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            Exl3Experts::new_on_device(parts, DType::BF16)
        };
        let (gate, up, down) = (
            projection(hidden, inter, 64, 500)?,
            projection(hidden, inter, 64, 600)?,
            projection(inter, hidden, 64, 700)?,
        );
        let xs = random_rows(tokens, hidden, 11)?
            .to_dtype(DType::BF16)?
            .to_device(&device)?;
        let ids = (0..tokens * topk)
            .map(|j| ((j * 5 + 2) % experts) as u32)
            .collect::<Vec<_>>();
        let ids = Tensor::from_vec(ids, (tokens, topk), &device)?;
        let weights = (0..tokens * topk)
            .map(|j| 0.25 + 0.1 * j as f32)
            .collect::<Vec<_>>();
        let weights = Tensor::from_vec(weights, (tokens, topk), &device)?;
        let moe = |x: &Tensor, i: &Tensor, w: &Tensor| -> Result<Tensor> {
            Ok(Exl3Experts::fused_silu_moe(&gate, &up, &down, x, i, w)?
                .expect("the decode kernels take these shapes"))
        };
        let together = bits(&moe(&xs, &ids, &weights)?)?;
        for (t, row) in together.iter().enumerate() {
            let alone = bits(&moe(
                &xs.narrow(0, t, 1)?,
                &ids.narrow(0, t, 1)?,
                &weights.narrow(0, t, 1)?,
            )?)?;
            assert_eq!(row, &alone[0], "experts: token {t}");
        }
        Ok(())
    }

    // experts kept in host memory (read over the bus, or from their device cache as it fills and evicts) give the bits
    // the same experts give on the device: one token (the decode kernels), five (a verify's) and a hundred (the grouped
    // prefill kernels)
    #[test]
    fn experts_in_host_memory_match_experts_on_the_device() -> Result<()> {
        const CACHE_SLOTS: usize = 3;
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let (experts, topk, hidden, inter) = (6, 2, 256, 384);
        let parts = |k: usize,
                     n: usize,
                     seed: u32|
         -> Result<Vec<(Tensor, Tensor, Tensor, Exl3Codebook)>> {
            (0..experts)
                .map(|e| {
                    let (t, u, v) = random_linear(k, n, 64, seed + 7 * e as u32)?;
                    Ok((t, u, v, Exl3Codebook::Mul1))
                })
                .collect()
        };
        let on = |p: &[(Tensor, Tensor, Tensor, Exl3Codebook)]| -> Result<Exl3Experts> {
            let p = p
                .iter()
                .map(|(t, u, v, c)| {
                    Ok((
                        t.to_device(&device)?,
                        u.to_device(&device)?,
                        v.to_device(&device)?,
                        *c,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            Exl3Experts::new_on_device(p, DType::BF16)
        };
        let (g, u, d) = (
            parts(hidden, inter, 800)?,
            parts(hidden, inter, 900)?,
            parts(inter, hidden, 1000)?,
        );
        let device_layer = (on(&g)?, on(&u)?, on(&d)?);
        let host_layer = (
            Exl3Experts::new_in_host(g, DType::BF16, &device, CACHE_SLOTS)?,
            Exl3Experts::new_in_host(u, DType::BF16, &device, CACHE_SLOTS)?,
            Exl3Experts::new_in_host(d, DType::BF16, &device, CACHE_SLOTS)?,
        );
        let bits =
            |t: Tensor| -> Result<Vec<Vec<f32>>> { t.to_dtype(DType::F32)?.to_vec2::<f32>() };
        // rounds with the cache's steps between them: experts land in slots and are evicted as the picks move
        for (round, tokens) in [1, 5, 100, 1, 5, 1, 1, 5].into_iter().enumerate() {
            crate::exl3::cache_step()?;
            device.synchronize()?;
            let xs = random_rows(tokens, hidden, 13 + round as u32)?
                .to_dtype(DType::BF16)?
                .to_device(&device)?;
            let ids = (0..tokens * topk)
                .map(|j| ((j * 5 + 3 + round) % experts) as u32)
                .collect::<Vec<_>>();
            let ids = Tensor::from_vec(ids, (tokens, topk), &device)?;
            let weights = (0..tokens * topk)
                .map(|j| 0.2 + 0.05 * (j % 7) as f32)
                .collect::<Vec<_>>();
            let weights = Tensor::from_vec(weights, (tokens, topk), &device)?;
            let run = |(g, u, d): &(Exl3Experts, Exl3Experts, Exl3Experts)| -> Result<Tensor> {
                Ok(Exl3Experts::fused_silu_moe(g, u, d, &xs, &ids, &weights)?
                    .expect("the kernels take these shapes"))
            };
            assert_eq!(
                bits(run(&host_layer)?)?,
                bits(run(&device_layer)?)?,
                "round {round}: {tokens} tokens"
            );
        }
        let cache = host_layer.0.cache.as_ref().expect("a cache of CACHE_SLOTS");
        assert!(
            cache.lock().unwrap().landed() > 0,
            "no expert landed in the cache"
        );
        Ok(())
    }

    // one bf16 row through the decode GEMV at 2 to 8 bpw (k split eight ways, three column groups) against the
    // reconstructed weight, and the same bits on a second run
    #[test]
    fn the_decode_gemv_matches_the_reconstructed_weight_and_repeats() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let (k, n) = (1024, 384);
        let mut ratios = Vec::new();
        for (words, codebook, seed) in [
            (32, Exl3Codebook::ThreeInst, 41),
            (48, Exl3Codebook::ThreeInst, 42),
            (64, Exl3Codebook::ThreeInst, 43),
            (48, Exl3Codebook::Mcg, 44),
            (32, Exl3Codebook::Mcg, 45),
            (96, Exl3Codebook::Mul1, 46),
            (80, Exl3Codebook::ThreeInst, 47),
            (96, Exl3Codebook::ThreeInst, 48),
            (128, Exl3Codebook::Mcg, 49),
        ] {
            let (trellis, suh, svh) = random_linear(k, n, words, seed)?;
            let weight = dense_weight(&trellis, &suh, &svh, codebook, DType::F32, &Device::Cpu)?;
            let layer = Exl3Layer::new_on_device(
                trellis.to_device(&device)?,
                suh.to_device(&device)?,
                svh.to_device(&device)?,
                codebook,
                None,
                DType::BF16,
            )?;
            let x = random_rows(1, k, seed + 30)?;
            let xb = x.to_dtype(DType::BF16)?.to_device(&device)?;
            let first = layer.forward_raw(&xb)?;
            let second = layer.forward_raw(&xb)?;
            assert_eq!(first.dtype(), DType::BF16);
            assert_eq!(
                first.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                second.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                "{codebook:?} {words}: runs differ"
            );
            let expected = x
                .to_dtype(DType::BF16)?
                .to_dtype(DType::F32)?
                .matmul(&weight.t()?)?;
            ratios.push((codebook, words, relative_error(&first, &expected)?));
        }
        // bf16 output rounding (2^-9) on top of the f16 operands
        assert!(ratios.iter().all(|r| r.2 < BF16_BOUND), "{ratios:?}");
        Ok(())
    }

    // m = 1 times by shape, to see how the kernels scale: run under nsys for their own durations
    #[test]
    #[ignore = "a benchmark"]
    fn decode_matmul_times_by_shape() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        const REPS: usize = 200;
        for (k, n, words) in [
            (2048, 512, 48),
            (2048, 1536, 48),
            (4096, 2048, 48),
            (4096, 8192, 48),
            (8192, 8192, 48),
            (2048, 12288, 48),
            (768, 16384, 48),
            (2048, 151936, 96),
        ] {
            let (t, u, v) = random_linear(k, n, words, 7)?;
            let layer = Exl3Layer::new_on_device(
                t.to_device(&device)?,
                u.to_device(&device)?,
                v.to_device(&device)?,
                Exl3Codebook::ThreeInst,
                None,
                DType::F16,
            )?;
            let x = random_rows(1, k, 3)?
                .to_dtype(DType::F16)?
                .to_device(&device)?;
            layer.forward_raw(&x)?;
            device.synchronize()?;
            let start = std::time::Instant::now();
            for _ in 0..REPS {
                layer.forward_raw(&x)?;
            }
            device.synchronize()?;
            let us = start.elapsed().as_secs_f64() * 1e6 / REPS as f64;
            let mb = (k * n * words / 128) as f64 / 1e6;
            eprintln!(
                "{k} x {n}: {us:.1} us a call, {mb:.1} MB, {:.0} GB/s",
                mb * 1e3 / us
            );
        }
        Ok(())
    }

    // the int8 prefill's weights decode straight from the trellis to the f16 reconstruction's values at the codebook's
    // scale, rounded and transposed (2 to 4 bpw)
    #[test]
    fn int8_prefill_weights_are_the_reconstruction_rounded_and_transposed() -> Result<()> {
        let Ok(Device::Cuda(dev)) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let (k, n) = (256, 384);
        let inv = super::I8_LEVELS / super::mul1_bound();
        for words in [32, 48, 64] {
            let (trellis, _, _) = random_linear(k, n, words, 9)?;
            let trellis = trellis.to_device(&Device::Cuda(dev.clone()))?;
            let (t_s, t_l) = trellis.storage_and_layout();
            let inference_tensor::Storage::Cuda(t_c) = &*t_s else {
                unreachable!("on CUDA")
            };
            let (tp, _t) = crate::utils::slice_ptr(t_c.as_cuda_slice::<i16>()?, t_l.start_offset());
            // SAFETY: both are written whole before they are read
            let (w, q) = unsafe { (dev.alloc::<half::f16>(k * n)?, dev.alloc::<i8>(n * k)?) };
            let ((wp, _w), (qp, _q)) = (
                crate::utils::slice_ptr(&w, 0),
                crate::utils::slice_ptr(&q, 0),
            );
            let stream = dev.cuda_stream().cu_stream();
            // SAFETY: the trellis is k / 16 x n / 16 tiles of `words` u16, w k x n, q n x k, on this stream
            let (a, b) = unsafe {
                (
                    super::ffi::launch_exl3_reconstruct(
                        wp as *mut half::f16,
                        tp as *const u16,
                        k as i32,
                        n as i32,
                        words as i32,
                        Exl3Codebook::Mul1 as i32,
                        stream,
                    ),
                    super::ffi::launch_exl3_trellis_wt_i8(
                        tp as *const u16,
                        qp as *mut i8,
                        inv,
                        k as i32,
                        n as i32,
                        words as i32,
                        Exl3Codebook::Mul1 as i32,
                        stream,
                    ),
                )
            };
            assert_eq!((a, b), (0, 0), "{words} words");
            drop((_t, _w, _q));
            let w = dev
                .cuda_stream()
                .clone_dtoh(&w)
                .map_err(inference_tensor::Error::wrap)?;
            let q = dev
                .cuda_stream()
                .clone_dtoh(&q)
                .map_err(inference_tensor::Error::wrap)?;
            for kk in 0..k {
                for nn in 0..n {
                    let expected = (w[kk * n + nn].to_f32() * inv).round_ties_even() as i8;
                    assert_eq!(q[nn * k + kk], expected, "{words} words, k {kk}, n {nn}");
                }
            }
        }
        Ok(())
    }

    // a bf16 prefill reconstruction reads and writes bf16 in its rotations, the same bits as casting around f16 and f32
    #[test]
    fn bf16_reconstruction_matches_the_cast_route() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let (k, n, rows) = (512, 384, super::RECON_MIN_ROWS + 16);
        let (t, u, v) = random_linear(k, n, 64, 11)?;
        let layer = Exl3Layer::new_on_device(
            t.to_device(&device)?,
            u.to_device(&device)?,
            v.to_device(&device)?,
            Exl3Codebook::Mul1,
            None,
            DType::BF16,
        )?;
        let x = random_rows(rows, k, 5)?
            .to_dtype(DType::BF16)?
            .to_device(&device)?;
        let direct = layer
            .recon_matmul(&x)?
            .expect("reconstructs past RECON_MIN_ROWS");
        let cast = layer
            .recon_matmul(&x.to_dtype(DType::F16)?)?
            .expect("reconstructs past RECON_MIN_ROWS")
            .to_dtype(DType::BF16)?;
        assert_eq!(direct.dtype(), DType::BF16);
        assert_eq!(
            direct
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            cast.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?
        );
        Ok(())
    }

    // verify-row times (1 and 8 rows) at 4 bpw mul1 shapes, as weight GB/s: a dense 27B's, then a 35B-A3B MoE's dense ones
    #[test]
    #[ignore = "a benchmark"]
    fn verify_gemv_times_by_rows() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        const REPS: usize = 200;
        const WORDS_4BPW: usize = 64;
        for (k, n) in [
            (5120, 17408),
            (17408, 5120),
            (5120, 10240),
            (6144, 5120),
            (5120, 12288),
            (2048, 8192),
            (4096, 2048),
            (2048, 4096),
            (2048, 512),
            (512, 2048),
        ] {
            let (t, u, v) = random_linear(k, n, WORDS_4BPW, 7)?;
            let layer = Exl3Layer::new_on_device(
                t.to_device(&device)?,
                u.to_device(&device)?,
                v.to_device(&device)?,
                Exl3Codebook::Mul1,
                None,
                DType::F16,
            )?;
            for rows in [1, 8] {
                let x = random_rows(rows, k, 3)?
                    .to_dtype(DType::F16)?
                    .to_device(&device)?;
                layer.forward_raw(&x)?;
                device.synchronize()?;
                let start = std::time::Instant::now();
                for _ in 0..REPS {
                    layer.forward_raw(&x)?;
                }
                device.synchronize()?;
                let us = start.elapsed().as_secs_f64() * 1e6 / REPS as f64;
                let mb = (k * n * WORDS_4BPW / 128) as f64 / 1e6;
                eprintln!(
                    "{k} x {n}, {rows} rows: {us:.1} us a call, {mb:.1} MB, {:.0} GB/s",
                    mb * 1e3 / us
                );
            }
        }
        Ok(())
    }

    // bf16 activations, u32 picks and f32 weights read in place come out as the cast route's f32 result rounded to bf16
    #[test]
    fn the_fused_moe_reads_and_writes_bf16_as_the_cast_route_does() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let (experts, topk, hidden, inter) = (6, 2, 256, 384);
        let projection = |k: usize, n: usize, words: usize, seed: u32| -> Result<Exl3Experts> {
            Exl3Experts::new_on_device(
                (0..experts)
                    .map(|e| {
                        let (t, u, v) = random_linear(k, n, words, seed + 7 * e as u32)?;
                        Ok((
                            t.to_device(&device)?,
                            u.to_device(&device)?,
                            v.to_device(&device)?,
                            Exl3Codebook::ThreeInst,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?,
                DType::BF16,
            )
        };
        let (gate, up, down) = (
            projection(hidden, inter, 48, 200)?,
            projection(hidden, inter, 48, 300)?,
            projection(inter, hidden, 64, 400)?,
        );
        for tokens in [1, 5] {
            let xs = random_rows(tokens, hidden, 9)?
                .to_dtype(DType::BF16)?
                .to_device(&device)?;
            let ids = (0..tokens * topk)
                .map(|j| ((j * 5 + 1) % experts) as u32)
                .collect::<Vec<_>>();
            // f16-exact weights, so the cast route's f16 copy holds the same values
            let weights = (0..tokens * topk)
                .map(|j| 0.25 + 0.5 * (j % topk) as f32)
                .collect::<Vec<_>>();
            let ids = Tensor::from_vec(ids, (tokens, topk), &device)?;
            let weights = Tensor::from_vec(weights, (tokens, topk), &device)?;
            let native = Exl3Experts::fused_silu_moe(&gate, &up, &down, &xs, &ids, &weights)?
                .expect("the fused kernels take these shapes");
            let cast = Exl3Experts::fused_silu_moe(
                &gate,
                &up,
                &down,
                &xs.to_dtype(DType::F16)?,
                &ids.to_dtype(DType::I64)?,
                &weights.to_dtype(DType::F16)?,
            )?
            .expect("the fused kernels take these shapes");
            assert_eq!(native.dtype(), DType::BF16);
            let (native, cast) = (
                native.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                cast.to_dtype(DType::BF16)?
                    .to_dtype(DType::F32)?
                    .to_vec2::<f32>()?,
            );
            assert_eq!(native, cast, "{tokens} tokens");
        }
        Ok(())
    }

    // a bf16 input through a fused group comes out as the cast route's f32 result rounded to bf16
    #[test]
    fn a_fused_group_reads_and_writes_bf16_as_the_cast_route_does() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let k = 256;
        let layers = [(384, 500), (128, 600), (256, 700)]
            .into_iter()
            .map(|(n, seed)| {
                let (t, u, v) = random_linear(k, n, 48, seed)?;
                Exl3Layer::new_on_device(
                    t.to_device(&device)?,
                    u.to_device(&device)?,
                    v.to_device(&device)?,
                    Exl3Codebook::ThreeInst,
                    None,
                    DType::BF16,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        for rows in [1, 4] {
            let x = random_rows(rows, k, 11)?
                .to_dtype(DType::BF16)?
                .to_device(&device)?;
            let native = layers[0]
                .fused_group(&[&layers[1], &layers[2]], &x)?
                .expect("these layers fuse");
            let cast = layers[0]
                .fused_group(&[&layers[1], &layers[2]], &x.to_dtype(DType::F32)?)?
                .expect("these layers fuse");
            for (n, c) in native.iter().zip(&cast) {
                assert_eq!(n.dtype(), DType::BF16);
                assert_eq!(
                    n.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                    c.to_dtype(DType::BF16)?
                        .to_dtype(DType::F32)?
                        .to_vec2::<f32>()?,
                    "{rows} rows"
                );
            }
        }
        Ok(())
    }

    // a fused group (q, k and v: one input, three widths, their own rotations) against each layer alone, in f32 and
    // f16 models, at one row and four
    #[test]
    fn a_fused_group_matches_its_layers() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let k = 256;
        let mut ratios = Vec::new();
        for dtype in [DType::F32, DType::F16] {
            let mut layers = Vec::new();
            let mut weights = Vec::new();
            for (n, seed) in [(384, 500), (128, 600), (256, 700)] {
                let (t, u, v) = random_linear(k, n, 48, seed)?;
                weights.push(dense_weight(
                    &t,
                    &u,
                    &v,
                    Exl3Codebook::ThreeInst,
                    DType::F32,
                    &Device::Cpu,
                )?);
                layers.push(Exl3Layer::new_on_device(
                    t.to_device(&device)?,
                    u.to_device(&device)?,
                    v.to_device(&device)?,
                    Exl3Codebook::ThreeInst,
                    None,
                    dtype,
                )?);
            }
            for rows in [1, 4] {
                let x = random_rows(rows, k, 11)?;
                let outs = layers[0]
                    .fused_group(
                        &[&layers[1], &layers[2]],
                        &x.to_dtype(dtype)?.to_device(&device)?,
                    )?
                    .expect("these layers fuse");
                for (out, w) in outs.iter().zip(&weights) {
                    ratios.push((dtype, rows, relative_error(out, &x.matmul(&w.t()?)?)?));
                }
            }
        }
        assert!(ratios.iter().all(|r| r.2 < F16_BOUND), "{ratios:?}");
        Ok(())
    }
}

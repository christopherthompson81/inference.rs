//! The Vulkan backend: storage in host-visible memory the iGPU and the CPU share, on `inference_vulkan`'s stream. An op
//! with no Vulkan kernel yet waits for the GPU, runs the CPU backend's on a copy and uploads the result, so a model
//! runs whole while its kernels are ported one at a time.

use std::sync::{Arc, Mutex, OnceLock};

use inference_vulkan::{
    BlockType, Bound, Buffer, CMP_WORD, CmpOperands, Context, E4M3_WORD, GSPLAT_PACKED_STRIDE,
    GSPLAT_TILE_SORT_SHARED_MAX, GsplatProjectBwd, GsplatProjectFwd, GsplatRasterBwd,
    GsplatRasterFwd, Half, I64Convert, MAX_DIMS, Map, MapOp, MatMul, MatOperand, MatVec,
    MatrixCores, NonZeroMode, Operand, RowOp, Rows, Select, Where, nonzero_dispatch_shape,
};

use crate::backend::{BackendDevice, BackendStorage};
use crate::conv::{ParamsConv1D, ParamsConv2D, ParamsConvTranspose1D, ParamsConvTranspose2D};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::{CpuStorage, DType, DeviceLocation, Layout, Result, Shape, Tensor, WithDType};

// a zero-element tensor still gets a buffer
const MIN_BUFFER_BYTES: usize = 16;
// below this an iGPU's serial scan beats chunked SSD (Radeon 780M, a Lightning layer: 38 against 43 ms at 3072, 61
// against 57 at 4096; `prompt_scan_time`)
const UNIFIED_CHUNKED_SCAN_MIN_SEQ: usize = 3584;
// paged prefill work (rows x context x heads x head size) an iGPU's submit takes, ~100 ms on a Radeon 780M; whole
// 4096-row chunks there passed amdgpu's job timeout by a 16K-token prompt. A discrete GPU takes the chunk whole: pieces
// of it leave most SMs idle (Gemma 4 12B's head-512 layers at 50K context: 40 rows, 20 workgroups on a 3090's 82)
const PAGED_PREFILL_WORK_PER_SUBMIT: usize = 16_000_000_000;
// rows a piece keeps at least, the scalar kernel's workgroup
const PAGED_PREFILL_MIN_PIECE_ROWS: usize = 8;
// a quantized cache's prompt attention past this many rows reads an f16 copy of its context, made once, through the
// f16 matrix-core kernel: the quantized one decodes the whole context again for every 8 rows
const DEQUANT_PREFILL_MIN_ROWS: usize = 64;
// the most bytes that copy may take (K and V), past which the prompt reads the quantized cache in place
const DEQUANT_PREFILL_MAX_BYTES: usize = 1 << 30;
// an f16 cache's dimensions a key row holds (16 bytes, vLLM's layout), and an f32 one's
const PAGED_X_F16: usize = 8;
const PAGED_X_F32: usize = 4;
// the positions a block of a prompt's own cache holds (paged_prompt_attn)
const PROMPT_CACHE_BLOCK: usize = 16;
// past this head a bidirectional prompt's full square ran slower on the paged kernels (cm2 head 512) than eager matmuls
const PROMPT_BIDIRECTIONAL_MAX_HEAD: usize = 256;
// pools a segment of a QSA selection's first pass (as CUDA's)
const QSA_SELECT_SEGMENT: usize = 8192;
// a selection of this many rows fills the GPU a workgroup a row, so a segment pass only adds work (a prompt chunk)
const QSA_SELECT_SPLIT_ROWS: usize = 64;

static CONTEXT: OnceLock<std::result::Result<Arc<Context>, String>> = OnceLock::new();
// the `vulkan:N` the process opened: the backend drives one device a process
static OPENED: OnceLock<usize> = OnceLock::new();

// the device goes before the libraries' own exit handlers, which otherwise tear the driver down under its threads
#[cfg(unix)]
extern "C" fn shut_down_at_exit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if let Some(Ok(context)) = CONTEXT.get() {
            context.shut_down();
        }
    });
}

// The driver's compiler registers exit handlers lazily, after ours, so they run first and free its state under its
// still-busy analysis thread (#1218). glibc runs the exiting thread's TLS destructors before any exit handler, so a
// guard on the main thread, armed by a startup constructor, shuts the device down ahead of them.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod exit_guard {
    struct Guard;

    impl Drop for Guard {
        fn drop(&mut self) {
            super::shut_down_at_exit();
        }
    }

    thread_local! {
        static GUARD: Guard = const { Guard };
    }

    extern "C" fn arm() {
        GUARD.with(|_| {});
    }

    #[used]
    #[unsafe(link_section = ".init_array")]
    pub(super) static ARM: extern "C" fn() = arm;
}

pub(crate) fn vk_err(err: inference_vulkan::Error) -> crate::Error {
    crate::Error::wrap(err)
}

/// The process's one Vulkan device, shared by every `VulkanDevice` so tensors made through any of them combine.
#[derive(Clone)]
pub struct VulkanDevice {
    context: Arc<Context>,
    seed: Arc<Mutex<u64>>,
}

impl std::fmt::Debug for VulkanDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VulkanDevice({})", self.context.device_name())
    }
}

impl VulkanDevice {
    pub fn context(&self) -> &Arc<Context> {
        &self.context
    }

    fn buffer(&self, bytes: usize) -> Result<Buffer> {
        Buffer::new(self.context.device(), word_bytes(bytes)).map_err(vk_err)
    }

    /// A buffer of `bytes` the device reads without an import's per-submit cost, allocated to size and never pooled,
    /// for a weight that lives as long as the model.
    pub(crate) fn weight_copy(&self, bytes: &[u8]) -> Result<Arc<Buffer>> {
        let mut buffer = Buffer::exact(self.context.device(), bytes.len()).map_err(vk_err)?;
        buffer.write(0, bytes).map_err(vk_err)?;
        Ok(Arc::new(buffer))
    }

    // as `weight_copy`, in host memory the device reads over the bus
    pub(crate) fn host_weight_copy(&self, bytes: &[u8]) -> Result<Arc<Buffer>> {
        let mut buffer = Buffer::exact_host(self.context.device(), bytes.len()).map_err(vk_err)?;
        buffer.write(0, bytes).map_err(vk_err)?;
        Ok(Arc::new(buffer))
    }

    fn storage_from_bytes(
        &self,
        bytes: &[u8],
        count: usize,
        dtype: DType,
    ) -> Result<VulkanStorage> {
        let mut buffer =
            Buffer::for_upload(self.context.device(), word_bytes(bytes.len())).map_err(vk_err)?;
        buffer.write(0, bytes).map_err(vk_err)?;
        Ok(VulkanStorage {
            buffer: Arc::new(buffer),
            device: self.clone(),
            count,
            dtype,
        })
    }
}

/// A tensor's elements in a host-visible Vulkan buffer.
pub struct VulkanStorage {
    buffer: Arc<Buffer>,
    device: VulkanDevice,
    count: usize,
    dtype: DType,
}

impl std::fmt::Debug for VulkanStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VulkanStorage({} x {:?})", self.count, self.dtype)
    }
}

fn bytes_of<T: WithDType>(values: &[T]) -> &[u8] {
    // SAFETY: every `WithDType` is plain old data, so its bytes are initialized and any alignment of u8 holds
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

// the buffer's first `count` values, once the GPU has finished writing them
fn values_of<T: WithDType>(buffer: &Buffer, count: usize) -> Result<Vec<T>> {
    let mut out = Vec::<T>::with_capacity(count);
    // SAFETY: the bytes are written in full below, and any bit pattern of a `WithDType` is valid
    unsafe {
        let bytes =
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), count * size_of::<T>());
        buffer.read_into(bytes).map_err(vk_err)?;
        out.set_len(count);
    }
    Ok(out)
}

macro_rules! cpu_bytes {
    ($storage:expr, |$values:ident| $body:expr) => {
        match $storage {
            CpuStorage::U8($values) => $body,
            CpuStorage::U32($values) => $body,
            CpuStorage::I16($values) => $body,
            CpuStorage::I32($values) => $body,
            CpuStorage::I64($values) => $body,
            CpuStorage::BF16($values) => $body,
            CpuStorage::F16($values) => $body,
            CpuStorage::F32($values) => $body,
            CpuStorage::F64($values) => $body,
            CpuStorage::F8E4M3($values) => $body,
            CpuStorage::F6E2M3($values)
            | CpuStorage::F6E3M2($values)
            | CpuStorage::F4($values)
            | CpuStorage::F8E8M0($values) => $body,
        }
    };
}

impl VulkanStorage {
    pub fn buffer(&self) -> &Arc<Buffer> {
        &self.buffer
    }

    pub fn count(&self) -> usize {
        self.count
    }

    // the CPU backend's copy, after the GPU has finished every write to it
    fn cpu(&self) -> Result<CpuStorage> {
        let (buffer, count) = (&self.buffer, self.count);
        Ok(match self.dtype {
            DType::U8 => CpuStorage::U8(values_of(buffer, count)?),
            DType::U32 => CpuStorage::U32(values_of(buffer, count)?),
            DType::I16 => CpuStorage::I16(values_of(buffer, count)?),
            DType::I32 => CpuStorage::I32(values_of(buffer, count)?),
            DType::I64 => CpuStorage::I64(values_of(buffer, count)?),
            DType::BF16 => CpuStorage::BF16(values_of(buffer, count)?),
            DType::F16 => CpuStorage::F16(values_of(buffer, count)?),
            DType::F32 => CpuStorage::F32(values_of(buffer, count)?),
            DType::F64 => CpuStorage::F64(values_of(buffer, count)?),
            DType::F8E4M3 => CpuStorage::F8E4M3(values_of(buffer, count)?),
            DType::F6E2M3 => CpuStorage::F6E2M3(values_of(buffer, count)?),
            DType::F6E3M2 => CpuStorage::F6E3M2(values_of(buffer, count)?),
            DType::F4 => CpuStorage::F4(values_of(buffer, count)?),
            DType::F8E8M0 => CpuStorage::F8E8M0(values_of(buffer, count)?),
        })
    }

    fn upload(&self, cpu: &CpuStorage) -> Result<Self> {
        self.device.storage_from_cpu_storage(cpu)
    }

    // an in-place op's result: the storage takes a buffer of `cpu`'s values
    fn replace(&mut self, cpu: &CpuStorage) -> Result<()> {
        *self = self.upload(cpu)?;
        Ok(())
    }
}

fn unary_op(name: &str) -> Option<MapOp> {
    Some(match name {
        "exp" => MapOp::Exp,
        "log" => MapOp::Log,
        "sin" => MapOp::Sin,
        "cos" => MapOp::Cos,
        "tanh" => MapOp::Tanh,
        "neg" => MapOp::Neg,
        "recip" => MapOp::Recip,
        "sqr" => MapOp::Sqr,
        "sqrt" => MapOp::Sqrt,
        "gelu" => MapOp::Gelu,
        "gelu_erf" => MapOp::GeluErf,
        "silu" => MapOp::Silu,
        "abs" => MapOp::Abs,
        "ceil" => MapOp::Ceil,
        "floor" => MapOp::Floor,
        "round" => MapOp::Round,
        "relu" => MapOp::Relu,
        "sign" => MapOp::Sign,
        "erf" => MapOp::Erf,
        _ => return None,
    })
}

fn binary_op(name: &str) -> Option<MapOp> {
    Some(match name {
        "add" => MapOp::Add,
        "sub" => MapOp::Sub,
        "mul" => MapOp::Mul,
        "div" => MapOp::Div,
        "maximum" => MapOp::Maximum,
        "minimum" => MapOp::Minimum,
        _ => return None,
    })
}

fn contiguous_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; dims.len()];
    for d in (0..dims.len().saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * dims[d + 1];
    }
    strides
}

// the dtypes whose elements the GPU copies as 32-bit words
fn word_sized(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::U32 | DType::I32)
}

// the dtypes whose elements the GPU copies bit for bit, as 32-, 16- or 8-bit units (an 8-byte one as two 32-bit words)
fn copyable(dtype: DType) -> bool {
    word_sized(dtype)
        || matches!(
            dtype,
            DType::U8
                | DType::F8E4M3
                | DType::BF16
                | DType::F16
                | DType::I16
                | DType::I64
                | DType::F64
        )
}

// the most dims a single copy dispatch of `dtype` takes: an 8-byte element's halves take one
fn copy_dims(dtype: DType) -> usize {
    MAX_DIMS - usize::from(dtype.size_in_bytes() == 8)
}

// drops size-1 dims and merges adjacent dims contiguous in both src and dst
fn coalesce_copy_dims(
    dims: &[usize],
    src_strides: &[usize],
    dst_strides: &[usize],
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut out_d = Vec::with_capacity(dims.len());
    let mut out_s = Vec::with_capacity(dims.len());
    let mut out_o = Vec::with_capacity(dims.len());
    for ((&d, &ss), &ds) in dims.iter().zip(src_strides).zip(dst_strides) {
        if d == 1 {
            continue;
        }
        if let (Some(pd), Some(ps), Some(po)) =
            (out_d.last_mut(), out_s.last_mut(), out_o.last_mut())
            && *ps == ss * d
            && *po == ds * d
        {
            *pd *= d;
            *ps = ss;
            *po = ds;
            continue;
        }
        out_d.push(d);
        out_s.push(ss);
        out_o.push(ds);
    }
    if out_d.is_empty() {
        out_d.push(1);
        out_s.push(0);
        out_o.push(0);
    }
    (out_d, out_s, out_o)
}

fn is_contiguous_strides(dims: &[usize], strides: &[usize]) -> bool {
    let mut expected = 1usize;
    for (&d, &s) in dims.iter().zip(strides).rev() {
        if d != 1 && s != expected {
            return false;
        }
        expected *= d;
    }
    true
}

// whether a contiguous conversion of `count` elements from `src` to `dst` runs on the GPU
fn can_convert_contiguous(src: DType, dst: DType, count: usize) -> bool {
    if src == dst {
        return copyable(src);
    }
    match (src, dst) {
        (DType::U32, DType::F32 | DType::I64 | DType::BF16 | DType::F16)
        | (DType::U8, DType::F32 | DType::U32 | DType::I64 | DType::BF16 | DType::F16)
        | (DType::F32, DType::U32 | DType::U8 | DType::I64 | DType::BF16 | DType::F16)
        | (DType::I64, DType::U32 | DType::F32 | DType::BF16 | DType::F16)
        | (
            DType::BF16 | DType::F16,
            DType::BF16 | DType::F16 | DType::F32 | DType::U32 | DType::U8 | DType::I64,
        ) => true,
        (DType::F32 | DType::BF16 | DType::F16, DType::F8E4M3)
        | (DType::F8E4M3, DType::F32 | DType::BF16 | DType::F16) => count.is_multiple_of(E4M3_WORD),
        _ => false,
    }
}

// the dtypes the elementwise and row kernels compute over (the 16-bit floats in f32)
fn computed(dtype: DType) -> bool {
    dtype == DType::F32 || half_of(dtype).is_some()
}

// the 16-bit float kernels' format for `dtype`
// a buffer's bytes in whole words, so kernels read bytes and halves a word at a time
fn word_bytes(bytes: usize) -> usize {
    bytes.next_multiple_of(CMP_WORD).max(MIN_BUFFER_BYTES)
}

fn half_of(dtype: DType) -> Option<Half> {
    match dtype {
        DType::BF16 => Some(Half::Bf16),
        DType::F16 => Some(Half::F16),
        _ => None,
    }
}

impl VulkanStorage {
    fn empty(&self, count: usize, dtype: DType) -> Result<Self> {
        Ok(Self {
            buffer: Arc::new(
                self.device
                    .buffer(word_bytes(count * dtype.size_in_bytes()))?,
            ),
            device: self.device.clone(),
            count,
            dtype,
        })
    }

    fn operand<'a>(&'a self, l: &'a Layout) -> Operand<'a> {
        Operand {
            buffer: &self.buffer,
            offset: l.start_offset(),
            strides: l.stride(),
        }
    }

    // `op` over `l`'s elements (and `rhs`'s, laid out as `rhs_l`) into a new contiguous storage of `self`'s dtype
    fn map_f32(
        &self,
        op: MapOp,
        l: &Layout,
        rhs: Option<(&Self, &Layout)>,
        params: [f32; 2],
    ) -> Result<Self> {
        let dims = l.shape().dims();
        let out = self.empty(l.shape().elem_count(), self.dtype)?;
        let strides = contiguous_strides(dims);
        let map = Map {
            op,
            dims,
            a: self.operand(l),
            b: rhs.map(|(rhs, rhs_l)| rhs.operand(rhs_l)),
            out: Operand {
                buffer: &out.buffer,
                offset: 0,
                strides: &strides,
            },
            params,
        };
        let half = half_of(self.dtype);
        self.device
            .context
            .record(|r| match half {
                Some(half) => r.map_half(&map, half),
                None => r.map_f32(&map),
            })
            .map_err(vk_err)?;
        Ok(out)
    }

    // `op` over u32 operands as integers, `params` affine's whole factors
    fn map_u32(
        &self,
        op: MapOp,
        l: &Layout,
        rhs: Option<(&Self, &Layout)>,
        params: [u32; 2],
    ) -> Result<Self> {
        let dims = l.shape().dims();
        let out = self.empty(l.shape().elem_count(), DType::U32)?;
        let strides = contiguous_strides(dims);
        let map = Map {
            op,
            dims,
            a: self.operand(l),
            b: rhs.map(|(rhs, rhs_l)| rhs.operand(rhs_l)),
            out: Operand {
                buffer: &out.buffer,
                offset: 0,
                strides: &strides,
            },
            params: [0.0; 2],
        };
        self.device
            .context
            .record(|r| r.map_u32(&map, params))
            .map_err(vk_err)?;
        Ok(out)
    }

    // `op` over signed 64-bit integer operands
    fn map_i64(&self, op: MapOp, l: &Layout, rhs: &Self, rhs_l: &Layout) -> Result<Self> {
        let dims = l.shape().dims();
        let out = self.empty(l.shape().elem_count(), DType::I64)?;
        let strides = contiguous_strides(dims);
        let map = Map {
            op,
            dims,
            a: self.operand(l),
            b: Some(rhs.operand(rhs_l)),
            out: Operand {
                buffer: &out.buffer,
                offset: 0,
                strides: &strides,
            },
            params: [0.0; 2],
        };
        self.device
            .context
            .record(|r| r.map_i64(&map))
            .map_err(vk_err)?;
        Ok(out)
    }

    // copies `src_l`'s elements of `self` into `dst` from `dst_offset`, at `dst_strides`, for any copyable dtype/rank
    fn copy_words(
        &self,
        src_l: &Layout,
        dst: &Self,
        dst_offset: usize,
        dst_strides: &[usize],
    ) -> Result<()> {
        if src_l.shape().elem_count() == 0 {
            return Ok(());
        }
        let (dims, src_strides, dst_strides) =
            coalesce_copy_dims(src_l.shape().dims(), src_l.stride(), dst_strides);
        let max_dims = copy_dims(self.dtype);
        let split = dims.len().saturating_sub(max_dims);
        let outer_dims = &dims[..split];
        let inner_dims = &dims[split..];
        let inner_src_strides = &src_strides[split..];
        let inner_dst_strides = &dst_strides[split..];
        let outer_count: usize = outer_dims.iter().product();
        let elem_bytes = self.dtype.size_in_bytes();
        let contig_dst = is_contiguous_strides(inner_dims, inner_dst_strides);

        self.device
            .context
            .record(|r| {
                for outer_idx in 0..outer_count {
                    let mut rest = outer_idx;
                    let mut s_off = src_l.start_offset();
                    let mut d_off = dst_offset;
                    for d in (0..split).rev() {
                        let c = rest % outer_dims[d];
                        rest /= outer_dims[d];
                        s_off += c * src_strides[d];
                        d_off += c * dst_strides[d];
                    }
                    match elem_bytes {
                        8 => {
                            let d8: Vec<usize> = inner_dims.iter().copied().chain([2]).collect();
                            let s8: Vec<usize> =
                                inner_src_strides.iter().map(|s| s * 2).chain([1]).collect();
                            let o8: Vec<usize> =
                                inner_dst_strides.iter().map(|s| s * 2).chain([1]).collect();
                            let map = Map {
                                op: MapOp::Copy,
                                dims: &d8,
                                a: Operand {
                                    buffer: &self.buffer,
                                    offset: s_off * 2,
                                    strides: &s8,
                                },
                                b: None,
                                out: Operand {
                                    buffer: &dst.buffer,
                                    offset: d_off * 2,
                                    strides: &o8,
                                },
                                params: [0.0; 2],
                            };
                            r.copy_b32(&map, 0)?;
                        }
                        4 | 2 => {
                            let map = Map {
                                op: MapOp::Copy,
                                dims: inner_dims,
                                a: Operand {
                                    buffer: &self.buffer,
                                    offset: s_off,
                                    strides: inner_src_strides,
                                },
                                b: None,
                                out: Operand {
                                    buffer: &dst.buffer,
                                    offset: d_off,
                                    strides: inner_dst_strides,
                                },
                                params: [0.0; 2],
                            };
                            if elem_bytes == 4 {
                                r.copy_b32(&map, 0)?;
                            } else {
                                r.copy_b16(&map, 0)?;
                            }
                        }
                        1 => {
                            let map = Map {
                                op: MapOp::Copy,
                                dims: inner_dims,
                                a: Operand {
                                    buffer: &self.buffer,
                                    offset: s_off,
                                    strides: inner_src_strides,
                                },
                                b: None,
                                out: Operand {
                                    buffer: &dst.buffer,
                                    offset: d_off,
                                    strides: inner_dst_strides,
                                },
                                params: [0.0; 2],
                            };
                            r.copy_b8(&map, 0, contig_dst && d_off.is_multiple_of(CMP_WORD))?;
                        }
                        _ => unreachable!("copyable covers 1, 2, 4, 8 byte dtypes"),
                    }
                }
                Ok(())
            })
            .map_err(vk_err)
    }

    // a contiguous copy of `l`'s elements
    fn contiguous_copy(&self, l: &Layout) -> Result<Self> {
        let out = self.empty(l.shape().elem_count(), self.dtype)?;
        self.copy_words(l, &out, 0, &contiguous_strides(l.shape().dims()))?;
        Ok(out)
    }

    // `count` contiguous values from element `from`, converted between f32 and a 16-bit float (one of the two f32)
    fn convert_half(&self, from: usize, count: usize, dtype: DType) -> Result<Self> {
        let out = self.empty(count, dtype)?;
        let widen = dtype == DType::F32;
        let half = half_of(if widen { self.dtype } else { dtype }).ok_or_else(|| {
            crate::Error::Msg(format!("no {:?} to {dtype:?} conversion", self.dtype))
        })?;
        self.device
            .context
            .record(|r| r.convert_half((&self.buffer, from), count, &out.buffer, widen, half))
            .map_err(vk_err)?;
        Ok(out)
    }

    // the whole 16-bit float storage as f32, its layouts as valid over the copy as over `self`
    fn widened(&self) -> Result<Self> {
        self.convert_half(0, self.count, DType::F32)
    }

    // index_select (`gather` false) or gather of 2-, 4- or 8-byte `self` by u32/i64 `ids` along `dim`
    fn select(
        &self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        dim: usize,
        gather: bool,
    ) -> Option<Result<Self>> {
        let elem_bytes = self.dtype.size_in_bytes();
        if !matches!(elem_bytes, 2 | 4 | 8) || !matches!(ids.dtype, DType::U32 | DType::I64) {
            return None;
        }
        let src_owned = if l.is_contiguous() {
            None
        } else {
            match self.contiguous_copy(l) {
                Ok(s) => Some(s),
                Err(err) => return Some(Err(err)),
            }
        };
        let (src_buf, src_base) = match &src_owned {
            Some(s) => (&s.buffer, 0),
            None => (&self.buffer, l.start_offset()),
        };
        let ids_owned = if ids.dtype == DType::I64 {
            match ids.to_dtype(ids_l, DType::U32) {
                Ok(i) => Some(i),
                Err(err) => return Some(Err(err)),
            }
        } else if !ids_l.is_contiguous() {
            match ids.contiguous_copy(ids_l) {
                Ok(i) => Some(i),
                Err(err) => return Some(Err(err)),
            }
        } else {
            None
        };
        let (ids_buf, ids_base) = match &ids_owned {
            Some(i) => (&i.buffer, 0),
            None => (&ids.buffer, ids_l.start_offset()),
        };
        // 16-bit rows of an even length select as words, half as many (an f16 KV cache's blocks); others as halves
        let two_byte = elem_bytes == 2;
        let dims = l.shape().dims();
        let left: usize = dims[..dim].iter().product();
        let right: usize = dims[dim + 1..].iter().product();
        let paired = two_byte && !gather && right.is_multiple_of(2) && src_base.is_multiple_of(2);
        let (words, src_offset) = if paired {
            (right / 2, src_base / 2)
        } else {
            (right, src_base)
        };
        let n = if gather {
            ids_l.shape().dims()[dim]
        } else {
            ids_l.shape().elem_count()
        };
        let out = match self.empty(left * n * right, self.dtype) {
            Ok(out) => out,
            Err(err) => return Some(Err(err)),
        };
        let recorded = self.device.context.record(|r| {
            let select = if elem_bytes == 8 {
                inference_vulkan::Recorder::select_b64
            } else if two_byte && !paired {
                inference_vulkan::Recorder::select_b16
            } else {
                inference_vulkan::Recorder::select_b32
            };
            select(
                r,
                &Select {
                    left,
                    src_dim: dims[dim],
                    right: words,
                    n,
                    gather,
                    src: (src_buf, src_offset),
                    ids: (ids_buf, ids_base),
                    out: &out.buffer,
                },
            )
        });
        Some(recorded.map_err(vk_err).map(|()| out))
    }

    // a transposed convolution on the GPU, or `None` where its kernel doesn't take the operands
    fn conv_transpose<'a>(
        &'a self,
        (l, kernel, kernel_l): (&Layout, &'a Self, &Layout),
        op: impl FnOnce(
            inference_vulkan::At<'a>,
            inference_vulkan::At<'a>,
            &'a Arc<inference_vulkan::Buffer>,
        ) -> inference_vulkan::ConvTranspose2d<'a>,
    ) -> Option<Result<Self>> {
        if !computed(self.dtype) || kernel.dtype != self.dtype {
            return None;
        }
        let x = (&self.buffer, l.start_offset());
        let w = (&kernel.buffer, kernel_l.start_offset());
        let probe = op(x, w, &self.buffer);
        let count = probe.batch * probe.c_out * probe.o_h * probe.o_w;
        Some(self.spatial_out(count, |r, out| {
            r.conv_transpose2d(
                &inference_vulkan::ConvTranspose2d { out, ..probe },
                half_of(self.dtype),
            )
        }))
    }

    fn pool2d(
        &self,
        l: &Layout,
        kernel: (usize, usize),
        stride: (usize, usize),
        op: inference_vulkan::PoolOp,
    ) -> Option<Result<Self>> {
        let (&[batch, channels, h, w], &[sb, sc, sh, sw]) = (l.dims(), l.stride()) else {
            return None;
        };
        if !computed(self.dtype) {
            return None;
        }
        let (o_h, o_w) = ((h - kernel.0) / stride.0 + 1, (w - kernel.1) / stride.1 + 1);
        Some(self.spatial_out(batch * channels * o_h * o_w, |r, out| {
            let op = inference_vulkan::Pool2d {
                op,
                batch,
                channels,
                o_h,
                o_w,
                kernel,
                stride,
                x: (&self.buffer, l.start_offset()),
                x_strides: [sb, sc, sh, sw],
                out,
            };
            r.pool2d(&op, half_of(self.dtype))
        }))
    }

    fn upsample2d(
        &self,
        l: &Layout,
        (o_h, o_w): (usize, usize),
        mode: inference_vulkan::UpsampleMode,
    ) -> Option<Result<Self>> {
        let (&[batch, channels, i_h, i_w], &[sb, sc, sh, sw]) = (l.dims(), l.stride()) else {
            return None;
        };
        if !computed(self.dtype) {
            return None;
        }
        Some(self.spatial_out(batch * channels * o_h * o_w, |r, out| {
            let op = inference_vulkan::Upsample2d {
                mode,
                batch,
                channels,
                i_h,
                i_w,
                o_h,
                o_w,
                x: (&self.buffer, l.start_offset()),
                x_strides: [sb, sc, sh, sw],
                out,
            };
            r.upsample2d(&op, half_of(self.dtype))
        }))
    }

    // a new `count`-element output of self's dtype, written by `record`
    fn spatial_out(
        &self,
        count: usize,
        record: impl FnOnce(
            &inference_vulkan::Recorder<'_>,
            &Arc<inference_vulkan::Buffer>,
        ) -> inference_vulkan::Result<()>,
    ) -> Result<Self> {
        let out = self.empty(count, self.dtype)?;
        self.device
            .context
            .record(|r| record(r, &out.buffer))
            .map_err(vk_err)?;
        Ok(out)
    }

    // `src` scattered into `self` (laid out as `l`) along `dim` in place, or `None` where the kernel doesn't take it:
    // f32 or 16-bit float values, u32 ids, every operand contiguous
    fn scatter_into(
        &self,
        l: &Layout,
        (ids, ids_l): (&Self, &Layout),
        (src, src_l): (&Self, &Layout),
        dim: usize,
        mode: inference_vulkan::ScatterMode,
    ) -> Option<Result<()>> {
        if !computed(self.dtype)
            || src.dtype != self.dtype
            || ids.dtype != DType::U32
            || ![l, ids_l, src_l].iter().all(|l| l.is_contiguous())
        {
            return None;
        }
        let dims = l.shape().dims();
        let src_dims = src_l.shape().dims();
        if dim >= dims.len() || src_dims.len() != dims.len() {
            return None;
        }
        let left: usize = dims[..dim].iter().product();
        let right: usize = dims[dim + 1..].iter().product();
        let recorded = self.device.context.record(|r| {
            r.scatter(&inference_vulkan::Scatter {
                mode,
                left,
                src_dim: src_dims[dim],
                dst_dim: dims[dim],
                right,
                half: half_of(self.dtype),
                ids: (&ids.buffer, ids_l.start_offset()),
                src: (&src.buffer, src_l.start_offset()),
                dst: (&self.buffer, l.start_offset()),
            })
        });
        Some(recorded.map_err(vk_err))
    }

    // whether the elementwise kernels compute over it: f32 or a 16-bit float, of a rank they take
    fn native(&self, l: &Layout) -> bool {
        computed(self.dtype) && l.shape().rank() <= MAX_DIMS
    }
}

/// `op` over `storage`'s contiguous last-dim rows (with `alpha` for RMS norm), or `None` where the kernel does not take it.
pub(crate) fn rows(
    storage: &VulkanStorage,
    l: &Layout,
    alpha: Option<(&VulkanStorage, &Layout)>,
    beta: Option<(&VulkanStorage, &Layout)>,
    op: RowOp,
    eps: f32,
) -> Result<Option<(VulkanStorage, Shape)>> {
    if storage.dtype == DType::U32 && op.reduces() && l.is_contiguous() && l.shape().rank() > 0 {
        let dims = l.shape().dims();
        let cols = dims[dims.len() - 1];
        let rows = l.shape().elem_count() / cols.max(1);
        let mut out_dims = dims.to_vec();
        *out_dims.last_mut().expect("rank checked") = 1;
        let out = storage.empty(rows, DType::U32)?;
        storage
            .device
            .context
            .record(|r| {
                r.rows_u32(
                    rows,
                    cols,
                    op,
                    (&storage.buffer, l.start_offset()),
                    (&out.buffer, 0),
                )
            })
            .map_err(vk_err)?;
        return Ok(Some((out, Shape::from(out_dims))));
    }
    let half = half_of(storage.dtype);
    let param_ok = |p: Option<(&VulkanStorage, &Layout)>| {
        p.is_none_or(|(a, al)| a.dtype == storage.dtype && al.is_contiguous())
    };
    let arg = matches!(op, RowOp::ArgMax | RowOp::ArgMin);
    if !computed(storage.dtype)
        || !l.is_contiguous()
        || l.shape().rank() == 0
        || !param_ok(alpha)
        || !param_ok(beta)
    {
        return Ok(None);
    }
    let dims = l.shape().dims();
    let cols = dims[dims.len() - 1];
    let rows = l.shape().elem_count() / cols.max(1);
    let (out_count, out_dtype, out_dims) = if op.reduces() {
        let mut out_dims = dims.to_vec();
        *out_dims.last_mut().expect("rank checked") = 1;
        let dtype = if arg { DType::U32 } else { storage.dtype };
        (rows, dtype, out_dims)
    } else {
        (rows * cols, storage.dtype, dims.to_vec())
    };
    let out = storage.empty(out_count, out_dtype)?;
    // few long rows reduce over many workgroups
    let split = half
        .is_none()
        .then(|| inference_vulkan::Rows::split_scratch_words(op, rows, cols))
        .flatten()
        .map(|words| -> Result<_> {
            let device = &storage.device;
            Ok((
                Arc::new(device.buffer(words * 4)?),
                Arc::new(device.buffer(words * 4)?),
            ))
        })
        .transpose()?;
    let softmax_stats = (op == RowOp::Softmax)
        .then(|| inference_vulkan::Rows::softmax_split_words(rows, cols))
        .flatten()
        .map(|words| storage.device.buffer(words * 4).map(Arc::new))
        .transpose()?;
    storage
        .device
        .context
        .record(|r| {
            let op = Rows {
                op,
                rows,
                cols,
                eps,
                x: &storage.buffer,
                x_offset: l.start_offset(),
                alpha: alpha.map(|(a, al)| (&a.buffer, al.start_offset())),
                beta: beta.map(|(b, bl)| (&b.buffer, bl.start_offset())),
                out: &out.buffer,
                out_offset: 0,
            };
            if let Some(stats) = &softmax_stats {
                return r.softmax_split(&op, half, stats);
            }
            match (half, &split) {
                (_, Some((values, indices))) => r.rows_split(&op, values, indices),
                (Some(half), None) => r.rows_half(&op, half),
                (None, None) => r.rows_f32(&op),
            }
        })
        .map_err(vk_err)?;
    Ok(Some((out, Shape::from(out_dims))))
}

pub(crate) fn sigmoid(
    storage: &VulkanStorage,
    l: &Layout,
) -> Result<Option<(VulkanStorage, Shape)>> {
    if !storage.native(l) {
        return Ok(None);
    }
    Ok(Some((
        storage.map_f32(MapOp::Sigmoid, l, None, [0.0; 2])?,
        l.shape().clone(),
    )))
}

pub(crate) fn nonzero(t: &Tensor) -> Result<Tensor> {
    if !t.is_contiguous() {
        return Err(crate::Error::RequiresContiguous { op: "nonzero" });
    }
    let mode = match t.dtype() {
        DType::U8 => NonZeroMode::U8,
        DType::U32 | DType::I32 => NonZeroMode::U32,
        DType::I64 => NonZeroMode::I64,
        DType::I16 => NonZeroMode::I16,
        DType::BF16 | DType::F16 => NonZeroMode::F16,
        DType::F32 => NonZeroMode::F32,
        DType::F64 => NonZeroMode::F64,
        dtype => crate::bail!("Vulkan nonzero does not support {dtype:?}"),
    };
    let dims = t.dims();
    if dims.len() > MAX_DIMS {
        crate::bail!(
            "Vulkan nonzero supports rank up to {MAX_DIMS}, got {}",
            dims.len()
        );
    }
    let n = t.elem_count();
    let rank = dims.len();
    let device = t.device().as_vulkan_device()?.clone();
    if n == 0 {
        let out = VulkanStorage {
            buffer: Arc::new(device.buffer(MIN_BUFFER_BYTES)?),
            device,
            count: 0,
            dtype: DType::U32,
        };
        return Ok(tensor_of(out, (0usize, rank)));
    }
    let (buf, at) = bound(t, t.dtype())?;
    let (groups, _) = nonzero_dispatch_shape(n);
    let counts_buf = Arc::new(device.buffer(word_bytes(groups * 4))?);
    device
        .context
        .record(|r| {
            r.nonzero_count(n, (&buf, at), mode, &counts_buf)?;
            Ok(())
        })
        .map_err(vk_err)?;
    let counts: Vec<u32> = values_of(&counts_buf, groups)?;
    let mut offsets = Vec::with_capacity(groups);
    let mut total: u32 = 0;
    for c in counts {
        offsets.push(total);
        total += c;
    }
    let total = total as usize;
    let out_count = total * rank;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(out_count * 4))?),
        device: device.clone(),
        count: out_count,
        dtype: DType::U32,
    };
    if total == 0 || rank == 0 {
        return Ok(tensor_of(out, (total, rank)));
    }
    let mut offsets_buf =
        Buffer::for_upload(device.context.device(), word_bytes(groups * 4)).map_err(vk_err)?;
    offsets_buf.write(0, bytes_of(&offsets)).map_err(vk_err)?;
    let offsets_buf = Arc::new(offsets_buf);
    device
        .context
        .record(|r| r.nonzero_write(dims, (&buf, at), mode, &offsets_buf, &out.buffer))
        .map_err(vk_err)?;
    Ok(tensor_of(out, (total, rank)))
}

const GSPLAT_CHANNELS: usize = 4;

fn bound_zero(t: &Tensor, dtype: DType) -> Result<Arc<Buffer>> {
    let (buf, off) = bound(t, dtype)?;
    if off != 0 {
        crate::bail!("Vulkan gsplat requires zero-offset buffers, got offset {off}");
    }
    Ok(buf)
}

pub(crate) fn gsplat_render(
    frame: &crate::vulkan::GsplatFrame<'_>,
) -> Result<crate::vulkan::GsplatRender> {
    let dev = frame.means.device().clone();
    let vk_dev = dev.as_vulkan_device()?.clone();
    let n = frame.means.dim(0)?;
    let (w, h, ts) = (frame.width, frame.height, frame.tile_size);
    let (tw, th) = (w.div_ceil(ts), h.div_ceil(ts));
    let n_tiles = tw * th;

    let zeros = |dims: &[usize], dtype: DType| Tensor::zeros(dims, dtype, &dev);
    let radii = zeros(&[n, 2], DType::I32)?;
    let means2d = zeros(&[n, 2], DType::F32)?;
    let depths = zeros(&[n], DType::F32)?;
    let conics = zeros(&[n, 3], DType::F32)?;
    let compensations = zeros(&[n], DType::F32)?;
    let opacities = zeros(&[n], DType::F32)?;
    let colors = zeros(&[n, GSPLAT_CHANNELS], DType::F32)?;

    let means_b = bound_zero(frame.means, DType::F32)?;
    let quats_b = bound_zero(frame.quats, DType::F32)?;
    let scales_b = bound_zero(frame.log_scales, DType::F32)?;
    let logits_b = bound_zero(frame.logit_opacities, DType::F32)?;
    let sh0_b = bound_zero(frame.sh0, DType::F32)?;
    let gate_b = frame.gate.map(|g| bound_zero(g, DType::F32)).transpose()?;
    let radii_b = bound_zero(&radii, DType::I32)?;
    let means2d_b = bound_zero(&means2d, DType::F32)?;
    let depths_b = bound_zero(&depths, DType::F32)?;
    let conics_b = bound_zero(&conics, DType::F32)?;
    let comp_b = bound_zero(&compensations, DType::F32)?;
    let opac_b = bound_zero(&opacities, DType::F32)?;
    let colors_b = bound_zero(&colors, DType::F32)?;

    let tile_counts = zeros(&[n_tiles.max(1)], DType::U32)?;
    let tile_counts_b = bound_zero(&tile_counts, DType::U32)?;
    vk_dev
        .context
        .record(|r| {
            r.gsplat_project_fwd(&GsplatProjectFwd {
                means: &means_b,
                quats: &quats_b,
                log_scales: &scales_b,
                logit_opacities: &logits_b,
                sh0: &sh0_b,
                viewmat: frame.viewmat,
                k: frame.k,
                n,
                width: w,
                height: h,
                eps2d: frame.eps2d,
                antialiased: frame.antialiased,
                near_plane: frame.near_plane,
                far_plane: frame.far_plane,
                radius_clip: frame.radius_clip,
                radii: &radii_b,
                means2d: &means2d_b,
                depths: &depths_b,
                conics: &conics_b,
                compensations: &comp_b,
                opacities: &opac_b,
                colors: &colors_b,
            })?;
            r.gsplat_tile_count(&radii_b, &means2d_b, &tile_counts_b, n, ts, tw, th)
        })
        .map_err(vk_err)?;

    let counts: Vec<u32> = if n_tiles == 0 {
        Vec::new()
    } else {
        values_of(&tile_counts_b, n_tiles)?
    };
    let mut offsets_host = Vec::with_capacity(n_tiles);
    let mut overflow_tiles = Vec::new();
    let mut total: u32 = 0;
    for &c in &counts {
        let start = total as usize;
        let count = c as usize;
        if count > GSPLAT_TILE_SORT_SHARED_MAX {
            overflow_tiles.push((start, count));
        }
        offsets_host.push(total as i32);
        total = total.checked_add(c).ok_or_else(|| {
            crate::Error::Msg("gsplat tile intersection count overflowed u32".into())
        })?;
    }
    let n_isects = total as usize;
    let offsets = Tensor::from_vec(offsets_host.clone(), (th, tw), &dev)?;
    let offsets_b = bound_zero(&offsets, DType::I32)?;
    let isects = n_isects.max(1);
    let flatten_ids = zeros(&[isects], DType::I32)?;
    let flatten_ids_b = bound_zero(&flatten_ids, DType::I32)?;

    if n_isects > 0 {
        let cursors_u32: Vec<u32> = offsets_host.iter().map(|&v| v as u32).collect();
        let mut cursors_buf =
            Buffer::for_upload(vk_dev.context.device(), word_bytes(n_tiles * 4)).map_err(vk_err)?;
        cursors_buf
            .write(0, bytes_of(&cursors_u32))
            .map_err(vk_err)?;
        let cursors_b = Arc::new(cursors_buf);
        let depths_flat_b = Arc::new(vk_dev.buffer(isects * 4)?);
        vk_dev
            .context
            .record(|r| {
                r.gsplat_tile_scatter(
                    &radii_b,
                    &means2d_b,
                    &depths_b,
                    &cursors_b,
                    &depths_flat_b,
                    &flatten_ids_b,
                    n,
                    ts,
                    tw,
                    th,
                )?;
                r.gsplat_tile_sort(
                    &offsets_b,
                    &depths_flat_b,
                    &flatten_ids_b,
                    n_tiles,
                    n_isects,
                )
            })
            .map_err(vk_err)?;
        for (start, count) in overflow_tiles {
            let p = count.next_power_of_two();
            let keys_pad = Arc::new(vk_dev.buffer(p * 4)?);
            let vals_pad = Arc::new(vk_dev.buffer(p * 4)?);
            let byte_off = (start * 4) as u64;
            let byte_len = (count * 4) as u64;
            let pad_bytes = (p * 4) as u64;
            vk_dev
                .context
                .record(|r| {
                    r.fill(keys_pad.buffer, pad_bytes, u32::MAX);
                    r.fill(vals_pad.buffer, pad_bytes, u32::MAX);
                    r.copy(depths_flat_b.buffer, byte_off, keys_pad.buffer, 0, byte_len);
                    r.copy(flatten_ids_b.buffer, byte_off, vals_pad.buffer, 0, byte_len);
                    r.gsplat_bitonic_sort(&keys_pad, &vals_pad, p)?;
                    r.copy(keys_pad.buffer, 0, depths_flat_b.buffer, byte_off, byte_len);
                    r.copy(vals_pad.buffer, 0, flatten_ids_b.buffer, byte_off, byte_len);
                    r.retain(depths_flat_b.clone());
                    r.retain(flatten_ids_b.clone());
                    r.retain(keys_pad.clone());
                    r.retain(vals_pad.clone());
                    Ok(())
                })
                .map_err(vk_err)?;
        }
    }

    let image = zeros(&[h, w, GSPLAT_CHANNELS], DType::F32)?;
    let alpha = zeros(&[h, w], DType::F32)?;
    let last_ids = zeros(&[h, w], DType::I32)?;
    let image_b = bound_zero(&image, DType::F32)?;
    let alpha_b = bound_zero(&alpha, DType::F32)?;
    let last_ids_b = bound_zero(&last_ids, DType::I32)?;
    vk_dev
        .context
        .record(|r| {
            r.gsplat_raster_fwd(&GsplatRasterFwd {
                means2d: &means2d_b,
                conics: &conics_b,
                colors: &colors_b,
                opacities: &opac_b,
                gate: gate_b.as_ref(),
                offsets: &offsets_b,
                flatten_ids: &flatten_ids_b,
                width: w,
                height: h,
                tile_size: ts,
                n_isects,
                image: &image_b,
                alphas: &alpha_b,
                last_ids: &last_ids_b,
            })
        })
        .map_err(vk_err)?;

    Ok(crate::vulkan::GsplatRender {
        image,
        alpha,
        radii,
        means2d,
        depths,
        conics,
        compensations,
        opacities,
        colors,
        offsets,
        flatten_ids,
        last_ids,
        n_isects,
    })
}

pub(crate) fn gsplat_render_backward(
    frame: &crate::vulkan::GsplatFrame<'_>,
    render: &crate::vulkan::GsplatRender,
    v_image: &Tensor,
    v_alpha: &Tensor,
    abs_grad: bool,
) -> Result<crate::vulkan::GsplatGrads> {
    let dev = frame.means.device().clone();
    let vk_dev = dev.as_vulkan_device()?.clone();
    let n = frame.means.dim(0)?;
    let zeros = |dims: &[usize]| Tensor::zeros(dims, DType::F32, &dev);
    let packed = zeros(&[n, GSPLAT_PACKED_STRIDE])?;
    let v_means = zeros(&[n, 3])?;
    let v_quats = zeros(&[n, 4])?;
    let v_log_scales = zeros(&[n, 3])?;
    let v_logit_opacities = zeros(&[n])?;
    let v_sh0 = zeros(&[n, 3])?;

    let means_b = bound_zero(frame.means, DType::F32)?;
    let quats_b = bound_zero(frame.quats, DType::F32)?;
    let scales_b = bound_zero(frame.log_scales, DType::F32)?;
    let logits_b = bound_zero(frame.logit_opacities, DType::F32)?;
    let sh0_b = bound_zero(frame.sh0, DType::F32)?;
    let gate_b = frame.gate.map(|g| bound_zero(g, DType::F32)).transpose()?;
    let radii_b = bound_zero(&render.radii, DType::I32)?;
    let means2d_b = bound_zero(&render.means2d, DType::F32)?;
    let conics_b = bound_zero(&render.conics, DType::F32)?;
    let comp_b = bound_zero(&render.compensations, DType::F32)?;
    let colors_b = bound_zero(&render.colors, DType::F32)?;
    let opac_b = bound_zero(&render.opacities, DType::F32)?;
    let offsets_b = bound_zero(&render.offsets, DType::I32)?;
    let flatten_b = bound_zero(&render.flatten_ids, DType::I32)?;
    let alpha_b = bound_zero(&render.alpha, DType::F32)?;
    let last_b = bound_zero(&render.last_ids, DType::I32)?;
    let v_image_b = bound_zero(v_image, DType::F32)?;
    let v_alpha_b = bound_zero(v_alpha, DType::F32)?;
    let packed_b = bound_zero(&packed, DType::F32)?;
    let v_means_b = bound_zero(&v_means, DType::F32)?;
    let v_quats_b = bound_zero(&v_quats, DType::F32)?;
    let v_scales_b = bound_zero(&v_log_scales, DType::F32)?;
    let v_logits_b = bound_zero(&v_logit_opacities, DType::F32)?;
    let v_sh0_b = bound_zero(&v_sh0, DType::F32)?;

    vk_dev
        .context
        .record(|r| {
            r.gsplat_raster_bwd(&GsplatRasterBwd {
                means2d: &means2d_b,
                conics: &conics_b,
                colors: &colors_b,
                opacities: &opac_b,
                gate: gate_b.as_ref(),
                offsets: &offsets_b,
                flatten_ids: &flatten_b,
                alphas: &alpha_b,
                last_ids: &last_b,
                v_image: &v_image_b,
                v_alphas: &v_alpha_b,
                packed_grads: &packed_b,
                width: frame.width,
                height: frame.height,
                tile_size: frame.tile_size,
                n_isects: render.n_isects,
                abs_grad,
            })?;
            r.gsplat_project_bwd(&GsplatProjectBwd {
                means: &means_b,
                quats: &quats_b,
                log_scales: &scales_b,
                logit_opacities: &logits_b,
                sh0: &sh0_b,
                viewmat: frame.viewmat,
                k: frame.k,
                n,
                width: frame.width,
                height: frame.height,
                eps2d: frame.eps2d,
                antialiased: frame.antialiased,
                radii: &radii_b,
                conics: &conics_b,
                compensations: &comp_b,
                packed_grads: &packed_b,
                v_means: &v_means_b,
                v_quats: &v_quats_b,
                v_log_scales: &v_scales_b,
                v_logit_opacities: &v_logits_b,
                v_sh0: &v_sh0_b,
            })
        })
        .map_err(vk_err)?;

    let means2d = packed.narrow(1, 0, 2)?.contiguous()?;
    let means2d_abs = abs_grad
        .then(|| packed.narrow(1, 2, 2)?.contiguous())
        .transpose()?;
    let gate = frame
        .gate
        .map(|_| packed.narrow(1, 12, 1)?.squeeze(1)?.contiguous())
        .transpose()?;

    Ok(crate::vulkan::GsplatGrads {
        means: v_means,
        quats: v_quats,
        log_scales: v_log_scales,
        logit_opacities: v_logit_opacities,
        sh0: v_sh0,
        gate,
        means2d,
        means2d_abs,
    })
}

pub(crate) fn gsplat_densify_stats(
    v_means2d: &Tensor,
    radii: &Tensor,
    width: usize,
    height: usize,
    grad2d: &Tensor,
    count: &Tensor,
    max_radii: &Tensor,
) -> Result<()> {
    let n = radii.dim(0)?;
    let vk_dev = radii.device().as_vulkan_device()?;
    let v_m2d_b = bound_zero(v_means2d, DType::F32)?;
    let radii_b = bound_zero(radii, DType::I32)?;
    let grad2d_b = bound_zero(grad2d, DType::F32)?;
    let count_b = bound_zero(count, DType::F32)?;
    let max_radii_b = bound_zero(max_radii, DType::F32)?;
    vk_dev
        .context
        .record(|r| {
            r.gsplat_densify_stats(
                &v_m2d_b,
                &radii_b,
                &grad2d_b,
                &count_b,
                &max_radii_b,
                n,
                width,
                height,
            )
        })
        .map_err(vk_err)
}

// a contiguous f32 or u32 Vulkan tensor's buffer and first element
pub(crate) fn rel_pos_attn(op: &crate::vulkan::RelPosAttn<'_>) -> Result<Option<Tensor>> {
    let f32 = DType::F32;
    let (batch, heads, positions, head_size) = op.q_content.dims4()?;
    let (_, _, keys, _) = op.k.dims4()?;
    let (_, _, p_rows, _) = op.positions.dims4()?;
    let device = op.q_content.device().as_vulkan_device()?.clone();
    let shapes_match = op.q_position.dims() == op.q_content.dims()
        && op.k.dims() == [batch, heads, keys, head_size]
        && op.v.dims() == op.k.dims()
        && op.positions.dims() == [batch, heads, p_rows, head_size];
    let operands = [op.q_content, op.q_position, op.k, op.v, op.positions];
    if !shapes_match
        || !operands.iter().all(|t| t.dtype() == f32)
        || !inference_vulkan::RelPosAttn::supports(head_size)
        || !device.context.has_matrix_cores()
        || op.pos_base + 1 < positions
        || op.pos_base + keys > p_rows
    {
        return Ok(None);
    }
    let [qc, qp, k, v, p] = operands.map(|t| t.contiguous());
    let [qc, qp, k, v, p] = [qc?, qp?, k?, v?, p?];
    let [qcb, qpb, kb, vb, pb] = [&qc, &qp, &k, &v, &p].map(|t| bound(t, f32));
    let [qcb, qpb, kb, vb, pb] = [qcb?, qpb?, kb?, vb?, pb?];
    if [qcb.1, qpb.1].iter().any(|o| o % 4 != 0) {
        return Ok(None);
    }
    // keys, values and positions as padded f16 tables the kernel loads matrices from
    let table = |x: &(Arc<Buffer>, usize), rows: usize| -> Result<Arc<Buffer>> {
        let bytes = inference_vulkan::RelPosAttn::table_bytes(batch, heads, rows, head_size);
        let table = Arc::new(device.buffer(bytes)?);
        let count = batch * heads * rows * head_size;
        device
            .context
            .record(|r| r.relpos_table((&x.0, x.1), count, head_size, &table))
            .map_err(vk_err)?;
        Ok(table)
    };
    let (kt, vt, pt) = (table(&kb, keys)?, table(&vb, keys)?, table(&pb, p_rows)?);
    let count = batch * heads * positions * head_size;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * 4)?),
        device: device.clone(),
        count,
        dtype: f32,
    };
    let piece = inference_vulkan::RelPosAttn::piece_positions(heads, keys, head_size);
    // a piece a record, so the stream submits between them
    for first in (0..positions).step_by(piece) {
        device
            .context
            .record(|r| {
                r.relpos_attn(&inference_vulkan::RelPosAttn {
                    batch,
                    heads,
                    positions,
                    keys,
                    head_size,
                    p_rows,
                    pos_base: op.pos_base,
                    first,
                    count: piece.min(positions - first),
                    qc: (&qcb.0, qcb.1),
                    qp: (&qpb.0, qpb.1),
                    k: &kt,
                    v: &vt,
                    p: &pt,
                    out: &out.buffer,
                })
            })
            .map_err(vk_err)?;
    }
    Ok(Some(tensor_of(out, (batch, heads, positions, head_size))))
}

// a kernel that takes f32 activations reads bf16 ones widened
fn widened(t: &Tensor) -> Result<Tensor> {
    t.to_dtype(DType::F32)?.contiguous()
}

fn bound(t: &Tensor, dtype: DType) -> Result<(Arc<Buffer>, usize)> {
    if !t.is_contiguous() {
        crate::bail!(
            "a Vulkan kernel takes contiguous {dtype:?}, got {:?}",
            t.layout()
        );
    }
    bound_strided(t, dtype)
}

// a tensor's buffer and first element, whatever its strides: for kernels that take them as words of their own
fn bound_strided(t: &Tensor, dtype: DType) -> Result<(Arc<Buffer>, usize)> {
    if t.dtype() != dtype {
        crate::bail!("a Vulkan kernel takes {dtype:?}, got {:?}", t.dtype());
    }
    match &*t.storage() {
        crate::Storage::Vulkan(s) => Ok((s.buffer.clone(), t.layout().start_offset())),
        _ => crate::bail!("a Vulkan kernel's operand is on {:?}", t.device()),
    }
}

pub(crate) fn write_from_host(writes: &[(&Tensor, &Tensor)]) -> Result<()> {
    let Some((first, _)) = writes.first() else {
        return Ok(());
    };
    let mut bytes = Vec::new();
    let mut targets = Vec::with_capacity(writes.len());
    for (dst, src) in writes {
        if dst.dtype() != src.dtype() || dst.elem_count() != src.elem_count() {
            crate::bail!(
                "a host write of {:?} {:?} into {:?} {:?}",
                src.dtype(),
                src.dims(),
                dst.dtype(),
                dst.dims()
            );
        }
        let (buffer, at) = bound(dst, dst.dtype())?;
        let src = src.contiguous()?;
        let from = bytes.len();
        match &*src.storage() {
            crate::Storage::Cpu(cpu) => {
                let start = src.layout().start_offset();
                let count = src.elem_count();
                cpu_bytes!(cpu, |values| bytes
                    .extend_from_slice(bytes_of(&values[start..start + count])))
            }
            _ => crate::bail!("a host write's source is on {:?}", src.device()),
        }
        let size = dst.dtype().size_in_bytes() as u64;
        targets.push((
            buffer,
            at as u64 * size,
            from as u64,
            (bytes.len() - from) as u64,
        ));
    }
    let context = first.device().as_vulkan_device()?.context.clone();
    let regions: Vec<_> = targets
        .iter()
        .map(|(buffer, at, from, len)| (&**buffer, *at, *from, *len))
        .collect();
    Buffer::write_many(context.device(), &bytes, &regions).map_err(vk_err)
}

// a copy of `t`'s bytes recorded but not submitted, and the context to flush
pub(crate) fn copy_later(
    t: &Tensor,
) -> Result<(
    inference_vulkan::PendingRead,
    Arc<inference_vulkan::Context>,
)> {
    let t = t.contiguous()?;
    let (buffer, at) = bound(&t, t.dtype())?;
    let size = t.dtype().size_in_bytes();
    let read = buffer
        .copy_later((at * size) as u64, t.elem_count() * size)
        .map_err(vk_err)?;
    Ok((read, t.device().as_vulkan_device()?.context.clone()))
}

/// A mapped host buffer the device copies from once the host sets an event, after writing it.
pub(crate) struct HostGate {
    payload: Arc<Buffer>,
    at: std::ptr::NonNull<u8>,
    event: Arc<inference_vulkan::kit::HostEvent>,
    context: Arc<Context>,
}

// SAFETY: the mapping lives as long as `payload`; the host writes it only while no gated copy reads it
unsafe impl Send for HostGate {}
unsafe impl Sync for HostGate {}

impl HostGate {
    pub(crate) fn new(device: &crate::Device, payload: usize) -> Result<Self> {
        let context = device.as_vulkan_device()?.context.clone();
        let buffer = Buffer::host(context.device(), payload).map_err(vk_err)?;
        let Some(at) = buffer.mapped_ptr() else {
            crate::bail!("a host gate's buffer is not mapped");
        };
        Ok(Self {
            payload: Arc::new(buffer),
            at,
            event: inference_vulkan::kit::HostEvent::new(context.device()).map_err(vk_err)?,
            context,
        })
    }

    pub(crate) fn wait_then_copy(&self, dst: &Tensor) -> Result<()> {
        let len = dst.elem_count() * dst.dtype().size_in_bytes();
        if len > self.payload.len() {
            crate::bail!(
                "a {len}-byte copy out of a {}-byte host gate",
                self.payload.len()
            );
        }
        let (buffer, at) = bound(dst, dst.dtype())?;
        let dst_at = (at * dst.dtype().size_in_bytes()) as u64;
        self.context
            .device()
            .record(|r| {
                r.wait_host_then_copy(&self.event, &self.payload, 0, &buffer, dst_at, len as u64);
                Ok(())
            })
            .map_err(vk_err)
    }

    pub(crate) fn write(&self, bytes: &[u8]) -> Result<()> {
        if bytes.len() > self.payload.len() {
            crate::bail!(
                "{} bytes into a {}-byte host gate",
                bytes.len(),
                self.payload.len()
            );
        }
        // SAFETY: the range is in the mapping; the caller writes only before setting the event the copy reading it waits on
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.at.as_ptr(), bytes.len()) };
        Ok(())
    }

    pub(crate) fn ring(&self) -> Result<()> {
        self.event.set().map_err(vk_err)
    }
}

pub(crate) fn read_u32_later(t: &Tensor) -> Result<inference_vulkan::PendingRead> {
    let (buffer, at) = bound(&t.contiguous()?, DType::U32)?;
    buffer
        .read_later((at * 4) as u64, t.elem_count() * 4)
        .map_err(vk_err)
}

fn tensor_of(storage: VulkanStorage, shape: impl Into<Shape>) -> Tensor {
    crate::tensor::from_storage(
        crate::Storage::Vulkan(storage),
        shape,
        crate::op::BackpropOp::none(),
        false,
    )
}

pub(crate) fn rope(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    positions: Option<&Tensor>,
    is_neox: bool,
) -> Result<Option<Tensor>> {
    let (batch, heads, seq, head_dim) = x.dims4()?;
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::BF16) {
        return Ok(None);
    }
    let rot = cos.dim(crate::D::Minus1)?;
    let device = x.device().as_vulkan_device()?.clone();
    // the tables in x's dtype, as the kernel reads them
    let table = |t: &Tensor| t.to_dtype(dtype)?.to_device(x.device())?.contiguous();
    let (cos, sin) = (table(cos)?, table(sin)?);
    let tokens = batch * seq;
    let rows = match positions {
        Some(_) => inference_vulkan::RopeRows::Positions,
        None if cos.elem_count() == tokens * rot => inference_vulkan::RopeRows::Tokens,
        None => inference_vulkan::RopeRows::Sequence,
    };
    // the kernel binds a positions buffer either way, unread without positions (an f32 to u32 cast would round-trip
    // through the host)
    let positions = match positions {
        Some(p) => p
            .to_dtype(DType::U32)?
            .to_device(x.device())?
            .contiguous()?,
        None => Tensor::zeros(1, DType::U32, x.device())?,
    };
    let x = x.contiguous()?;
    let [xb, cb, sb, pb] = [
        bound(&x, dtype)?,
        bound(&cos, dtype)?,
        bound(&sin, dtype)?,
        bound(&positions, DType::U32)?,
    ];
    let count = x.elem_count();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * dtype.size_in_bytes())?),
        device: device.clone(),
        count,
        dtype,
    };
    device
        .context
        .record(|r| {
            r.rope(&inference_vulkan::Rope {
                batch,
                heads,
                seq,
                head_dim,
                rot,
                rows,
                neox: is_neox,
                x: (&xb.0, xb.1),
                cos: (&cb.0, cb.1),
                sin: (&sb.0, sb.1),
                positions: (&pb.0, pb.1),
                out: &out.buffer,
                bf16: dtype == DType::BF16,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, (batch, heads, seq, head_dim))))
}

pub(crate) fn qkv_norm_rope(
    op: &crate::vulkan::QkvNormRope<'_>,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    let f32 = DType::F32;
    let on_vulkan = |t: &Tensor, dtype: DType| {
        t.device().is_vulkan() && t.dtype() == dtype && t.is_contiguous()
    };
    let (batch, q_heads, seq, head_dim) = op.q.dims4()?;
    let (k_batch, kv_heads, k_seq, k_head) = op.k.dims4()?;
    let Ok((_, rot)) = op.cos.dims2() else {
        return Ok(None);
    };
    let rows = batch * seq * (q_heads + 2 * kv_heads);
    if (k_batch, k_seq, k_head) != (batch, seq, head_dim)
        || op.v.dims() != op.k.dims()
        || ![op.q, op.k, op.v, op.cos, op.sin]
            .iter()
            .all(|t| on_vulkan(t, f32))
        || ![op.q_norm.0, op.k_norm.0, op.v_norm.0]
            .iter()
            .all(|w| on_vulkan(w, f32) && w.elem_count() == head_dim)
        || op.sin.dims() != op.cos.dims()
        || !on_vulkan(op.positions, DType::U32)
        || op.positions.elem_count() != batch * seq
        || !inference_vulkan::QkvNormRope::fits(rows, head_dim, rot)
    {
        return Ok(None);
    }
    let [qb, kb, vb, cb, sb] = [op.q, op.k, op.v, op.cos, op.sin].map(|t| bound(t, f32));
    let [wq, wk, wv] = [op.q_norm.0, op.k_norm.0, op.v_norm.0].map(|t| bound(t, f32));
    let (qb, kb, vb, cb, sb, wq, wk, wv) = (qb?, kb?, vb?, cb?, sb?, wq?, wk?, wv?);
    let pb = bound(op.positions, DType::U32)?;
    let device = op.q.device().as_vulkan_device()?.clone();
    let storage = |count: usize| -> Result<VulkanStorage> {
        Ok(VulkanStorage {
            buffer: Arc::new(device.buffer(count * 4)?),
            device: device.clone(),
            count,
            dtype: f32,
        })
    };
    let (oq, ok, ov) = (
        storage(op.q.elem_count())?,
        storage(op.k.elem_count())?,
        storage(op.v.elem_count())?,
    );
    device
        .context
        .record(|r| {
            r.qkv_norm_rope(&inference_vulkan::QkvNormRope {
                batch,
                q_heads,
                kv_heads,
                seq,
                head_dim,
                rot,
                neox: op.is_neox,
                q: ((&qb.0, qb.1), (&wq.0, wq.1), op.q_norm.1),
                k: ((&kb.0, kb.1), (&wk.0, wk.1), op.k_norm.1),
                v: ((&vb.0, vb.1), (&wv.0, wv.1), op.v_norm.1),
                cos: (&cb.0, cb.1),
                sin: (&sb.0, sb.1),
                positions: (&pb.0, pb.1),
                out: [&oq.buffer, &ok.buffer, &ov.buffer],
            })
        })
        .map_err(vk_err)?;
    Ok(Some((
        tensor_of(oq, op.q.dims()),
        tensor_of(ok, op.k.dims()),
        tensor_of(ov, op.v.dims()),
    )))
}

pub(crate) fn gdn_recurrence(
    op: &crate::vulkan::GdnRecurrence<'_>,
) -> Result<Option<(Tensor, Tensor)>> {
    let (batch, seq, conv_dim) = op.mixed.dims3()?;
    let (state_batch, v_heads, head_k, head_v) = op.state.dims4()?;
    let f32 = DType::F32;
    // mixed, b and a in one activation dtype, the state and gate weights f32
    let act = op.mixed.dtype();
    if state_batch != batch
        || !inference_vulkan::GdnRecurrence::supports(head_k, head_v)
        || op.b.dims3()? != (batch, seq, v_heads)
        || op.a.dims3()? != (batch, seq, v_heads)
        || !matches!(act, DType::F32 | DType::BF16)
        || [op.b, op.a].iter().any(|t| t.dtype() != act)
        || [op.a_log, op.dt_bias, op.state]
            .iter()
            .any(|t| t.dtype() != f32)
    {
        return Ok(None);
    }
    let [mixed, b, a] = [op.mixed, op.b, op.a].map(|t| t.contiguous());
    let [mixed, b, a] = [mixed?, b?, a?];
    let [a_log, dt_bias, state] = [op.a_log, op.dt_bias, op.state].map(|t| t.contiguous());
    let [a_log, dt_bias, state] = [a_log?, dt_bias?, state?];
    let [mb, bb, ab] = [&mixed, &b, &a].map(|t| bound(t, act));
    let [mb, bb, ab] = [mb?, bb?, ab?];
    let [a_logb, dt_biasb, sb] = [&a_log, &dt_bias, &state].map(|t| bound(t, f32));
    let [a_logb, dt_biasb, sb] = [a_logb?, dt_biasb?, sb?];
    if [a_logb.1, dt_biasb.1] != [0; 2] {
        crate::bail!("the GDN recurrence reads a_log and dt_bias from their buffers' start");
    }
    let device = op.mixed.device().as_vulkan_device()?.clone();
    let alloc = |count: usize, dtype: DType| -> Result<VulkanStorage> {
        Ok(VulkanStorage {
            buffer: Arc::new(device.buffer(count * dtype.size_in_bytes())?),
            device: device.clone(),
            count,
            dtype,
        })
    };
    // in place only where the caller's tensor is itself the contiguous state, so the write lands in its storage
    let in_place = op.in_place && op.state.is_contiguous() && op.state.dtype() == f32;
    let state_out = if in_place {
        None
    } else {
        Some(alloc(state.elem_count(), f32)?)
    };
    let out = alloc(batch * seq * v_heads * head_v, act)?;
    device
        .context
        .record(|r| {
            r.gdn_recurrence(&inference_vulkan::GdnRecurrence {
                batch,
                seq,
                k_heads: op.k_heads,
                v_heads,
                head_k,
                head_v,
                conv_dim,
                key_dim: op.k_heads * head_k,
                tiled: op.tiled,
                eps: op.eps,
                mixed: (&mb.0, mb.1),
                b: (&bb.0, bb.1),
                a: (&ab.0, ab.1),
                a_log: &a_logb.0,
                dt_bias: &dt_biasb.0,
                state_in: (&sb.0, sb.1),
                state_out: match &state_out {
                    Some(fresh) => (&fresh.buffer, 0),
                    None => (&sb.0, sb.1),
                },
                out: &out.buffer,
                bf16: act == DType::BF16,
            })
        })
        .map_err(vk_err)?;
    let state = match state_out {
        Some(fresh) => tensor_of(fresh, (batch, v_heads, head_k, head_v)),
        None => op.state.clone(),
    };
    Ok(Some((tensor_of(out, (batch, seq, v_heads, head_v)), state)))
}

pub(crate) fn kda(op: &crate::vulkan::Kda<'_>) -> Result<Option<Tensor>> {
    let (batch, seq, hidden) = op.q.dims3()?;
    let act = op.q.dtype();
    let half = half_of(act);
    if !inference_vulkan::Kda::supports(op.head)
        || hidden != op.heads * op.head
        || !(half.is_some() || act == DType::F32)
        || op.state.dtype() != DType::F32
        || !op.state.is_contiguous()
    {
        return Ok(None);
    }
    let same = |t: &Tensor| t.to_dtype(act)?.contiguous();
    let [q, k, v, f, gate, b] = [op.q, op.k, op.v, op.f, op.gate, op.b].map(same);
    let [q, k, v, f, gate, b] = [q?, k?, v?, f?, gate?, b?];
    // the vectors are read from their buffers' start
    let from_start = |t: &Tensor| -> Result<Tensor> {
        let t = t.to_dtype(DType::F32)?.flatten_all()?.contiguous()?;
        if t.layout().start_offset() == 0 {
            Ok(t)
        } else {
            t.copy()
        }
    };
    let [dt_bias, a_log, norm_w] = [op.dt_bias, op.a_log, op.norm_w].map(from_start);
    let [dt_bias, a_log, norm_w] = [dt_bias?, a_log?, norm_w?];
    let slots = op
        .slots
        .map(|s| s.to_dtype(DType::U32)?.contiguous())
        .transpose()?;
    let inputs = [&q, &k, &v, &f, &gate, &b].map(|t| bound(t, act));
    let [qb, kb, vb, fb, gb, bb] = inputs;
    let inputs = [qb?, kb?, vb?, fb?, gb?, bb?];
    let [dt_bias, a_log, norm_w] = [&dt_bias, &a_log, &norm_w].map(|t| bound(t, DType::F32));
    let [dt_bias, a_log, norm_w] = [dt_bias?, a_log?, norm_w?];
    let slots = slots.as_ref().map(|s| bound(s, DType::U32)).transpose()?;
    let state = bound(op.state, DType::F32)?;
    let device = op.q.device().as_vulkan_device()?.clone();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(batch * seq * hidden * act.size_in_bytes()))?),
        device: device.clone(),
        count: batch * seq * hidden,
        dtype: act,
    };
    device
        .context
        .record(|r| {
            r.kda(&inference_vulkan::Kda {
                batch,
                seq,
                heads: op.heads,
                head: op.head,
                inputs: [0, 1, 2, 3, 4, 5].map(|i| (&inputs[i].0, inputs[i].1)),
                dt_bias: &dt_bias.0,
                a_log: &a_log.0,
                norm_w: &norm_w.0,
                slots: slots.as_ref().map(|s| (&s.0, s.1)),
                state: (&state.0, state.1),
                out: &out.buffer,
                half,
                norm_eps: op.norm_eps,
                gate_lower_bound: op.gate_lower_bound,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, (batch, seq, hidden))))
}

pub(crate) fn rwkv_time_mix(op: &crate::vulkan::RwkvTimeMix<'_>) -> Result<Option<Tensor>> {
    use crate::vulkan::RwkvMix;
    let Some(r) = op.inputs[0] else {
        crate::bail!("an RWKV time-mix without its receptance");
    };
    let (batch, seq, hidden) = r.dims3()?;
    let act = r.dtype();
    let half = half_of(act);
    let mix = match op.mix {
        RwkvMix::Rwkv7 => inference_vulkan::RwkvMix::Rwkv7,
        RwkvMix::Rwkv6 => inference_vulkan::RwkvMix::Rwkv6,
        RwkvMix::Qrwkv6 => inference_vulkan::RwkvMix::Qrwkv6,
    };
    if !inference_vulkan::RwkvTimeMix::supports(mix, op.head)
        || hidden != op.heads * op.head
        || !(half.is_some() || act == DType::F32)
        || op.state.dtype() != DType::F32
        || !op.state.is_contiguous()
    {
        return Ok(None);
    }
    let inputs = op
        .inputs
        .map(|t| t.map(|t| t.to_dtype(act)?.contiguous()).transpose());
    let [i0, i1, i2, i3, i4, i5, i6, i7] = inputs;
    let inputs = [i0?, i1?, i2?, i3?, i4?, i5?, i6?, i7?];
    // the vectors are read from their buffers' start
    let from_start = |t: &Tensor| -> Result<Tensor> {
        let t = t.to_dtype(DType::F32)?.flatten_all()?.contiguous()?;
        if t.layout().start_offset() == 0 {
            Ok(t)
        } else {
            t.copy()
        }
    };
    let vectors = op.vectors.map(|t| t.map(from_start).transpose());
    let [v0, v1, v2, v3, v4] = vectors;
    let vectors = [v0?, v1?, v2?, v3?, v4?];
    let inputs = inputs
        .each_ref()
        .map(|t| t.as_ref().map(|t| bound(t, act)).transpose());
    let [i0, i1, i2, i3, i4, i5, i6, i7] = inputs;
    let inputs = [i0?, i1?, i2?, i3?, i4?, i5?, i6?, i7?];
    let vectors = vectors
        .each_ref()
        .map(|t| t.as_ref().map(|t| bound(t, DType::F32)).transpose());
    let [v0, v1, v2, v3, v4] = vectors;
    let vectors = [v0?, v1?, v2?, v3?, v4?];
    let state = bound(op.state, DType::F32)?;
    let device = r.device().as_vulkan_device()?.clone();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(batch * seq * hidden * act.size_in_bytes()))?),
        device: device.clone(),
        count: batch * seq * hidden,
        dtype: act,
    };
    device
        .context
        .record(|rec| {
            rec.rwkv_time_mix(&inference_vulkan::RwkvTimeMix {
                mix,
                batch,
                seq,
                heads: op.heads,
                kv_heads: op.kv_heads,
                head: op.head,
                inputs: inputs
                    .each_ref()
                    .map(|i| i.as_ref().map(|(b, at)| (b, *at))),
                vectors: vectors.each_ref().map(|v| v.as_ref().map(|(b, _)| b)),
                state: (&state.0, state.1),
                out: &out.buffer,
                half,
                norm_eps: op.norm_eps,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, (batch, seq, hidden))))
}

const _: () = assert!(
    crate::vulkan::SCAN_STEP_MAX_STATE == inference_vulkan::SCAN_MAX_STATE
        && crate::vulkan::SCAN_CHUNKED_STATE == inference_vulkan::SCAN_CHUNKED_STATE
);

/// The u32 indices sorting each contiguous row of `last_dim` values, or `None` for a dtype the kernels don't take.
pub(crate) fn arg_sort(
    storage: &VulkanStorage,
    layout: &Layout,
    ascending: bool,
    last_dim: usize,
) -> Result<Option<VulkanStorage>> {
    let values = match storage.dtype {
        DType::F32 => inference_vulkan::SortValues::F32,
        DType::U32 => inference_vulkan::SortValues::U32,
        dtype => match half_of(dtype) {
            Some(half) => inference_vulkan::SortValues::Half(half),
            None => return Ok(None),
        },
    };
    if !layout.is_contiguous() || last_dim == 0 {
        return Ok(None);
    }
    let count = layout.shape().elem_count();
    let rows = count / last_dim;
    let out = storage.empty(count, DType::U32)?;
    let scratch = inference_vulkan::ArgSort::scratch_bytes(rows, last_dim)
        .map(|bytes| -> Result<[Arc<Buffer>; 2]> {
            Ok([
                Arc::new(storage.device.buffer(bytes)?),
                Arc::new(storage.device.buffer(bytes)?),
            ])
        })
        .transpose()?;
    storage
        .device
        .context
        .record(|r| {
            r.arg_sort(&inference_vulkan::ArgSort {
                rows,
                cols: last_dim,
                ascending,
                values,
                src: (&storage.buffer, layout.start_offset()),
                out: &out.buffer,
                scratch: scratch.as_ref().map(|[k, i]| [k, i]),
            })
        })
        .map_err(vk_err)?;
    Ok(Some(out))
}

pub(crate) fn ssm_scan_step(step: &crate::vulkan::ScanStep<'_>) -> Result<Tensor> {
    let unified = step.x.device().as_vulkan_device()?.context.is_unified();
    let chunked = !unified || step.x.dim(1)? >= UNIFIED_CHUNKED_SCAN_MIN_SEQ;
    scan_step(step, chunked)
}

fn scan_step(step: &crate::vulkan::ScanStep<'_>, chunked: bool) -> Result<Tensor> {
    let (batch, seq, heads, head_dim) = step.x.dims4()?;
    let (_, _, groups, state) = step.b.dims4()?;
    let f32 = DType::F32;
    let (x, dt, b, c) = (
        bound(step.x, f32)?,
        bound(step.dt, f32)?,
        bound(step.b, f32)?,
        bound(step.c, f32)?,
    );
    let (a, d, dt_bias) = (
        bound(step.a, f32)?,
        bound(step.d, f32)?,
        bound(step.dt_bias, f32)?,
    );
    let a_per_state = match step.a.dims() {
        [h] if *h == heads => false,
        [h, st] if *h == heads && *st == state => true,
        dims => crate::bail!(
            "the scan step takes a of shape ({heads},) or ({heads}, {state}), got {dims:?}"
        ),
    };
    let (pool, slots) = (bound(step.pool, f32)?, bound(step.slots, DType::U32)?);
    if [a.1, d.1, dt_bias.1] != [0; 3] {
        crate::bail!("the scan step reads a, d and dt_bias from their buffers' start");
    }
    let device = step.x.device().as_vulkan_device()?.clone();
    let count = batch * seq * heads * head_dim;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * 4)?),
        device: device.clone(),
        count,
        dtype: f32,
    };
    let scratch = inference_vulkan::ScanStep::chunked_scratch_bytes(batch, seq, heads, head_dim)
        .filter(|_| !a_per_state && chunked && state == inference_vulkan::SCAN_CHUNKED_STATE)
        .map(|bytes| device.buffer(bytes).map(Arc::new))
        .transpose()?;
    device
        .context
        .record(|r| {
            r.ssm_scan_step(&inference_vulkan::ScanStep {
                batch,
                seq,
                heads,
                head_dim,
                groups,
                state,
                a_per_state,
                dt_range: step.dt_range,
                x: (&x.0, x.1),
                dt: (&dt.0, dt.1),
                a: &a.0,
                b: (&b.0, b.1),
                c: (&c.0, c.1),
                d: &d.0,
                dt_bias: &dt_bias.0,
                pool: (&pool.0, pool.1),
                slots: (&slots.0, slots.1),
                out: &out.buffer,
                scratch: scratch.as_ref(),
            })
        })
        .map_err(vk_err)?;
    Ok(tensor_of(out, (batch, seq, heads, head_dim)))
}

pub(crate) fn ssm_conv_step(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    pool: &Tensor,
    slots: &Tensor,
) -> Result<Tensor> {
    let (batch, seq, channels) = x.dims3()?;
    let kernel = weight.dim(1)?;
    // every float operand the pool's dtype, f32 or bf16
    let dtype = pool.dtype();
    let (xb, wb, pb, sb) = (
        bound(x, dtype)?,
        bound(weight, dtype)?,
        bound(pool, dtype)?,
        bound(slots, DType::U32)?,
    );
    let bias = bias.map(|b| bound(b, dtype)).transpose()?;
    let device = x.device().as_vulkan_device()?.clone();
    let count = batch * seq * channels;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * dtype.size_in_bytes())?),
        device: device.clone(),
        count,
        dtype,
    };
    device
        .context
        .record(|r| {
            r.ssm_conv_step(&inference_vulkan::ConvStep {
                batch,
                seq,
                channels,
                kernel,
                x: (&xb.0, xb.1),
                weight: (&wb.0, wb.1),
                bias: bias.as_ref().map(|b| (&b.0, b.1)),
                pool: (&pb.0, pb.1),
                slots: (&sb.0, sb.1),
                out: &out.buffer,
                bf16: dtype == DType::BF16,
            })
        })
        .map_err(vk_err)?;
    Ok(tensor_of(out, (batch, seq, channels)))
}

pub(crate) fn depth_mix(
    blocks: Option<&Tensor>,
    cur: &Tensor,
    queries: &Tensor,
    eps: f32,
) -> Result<Option<Tensor>> {
    let f32 = DType::F32;
    let (rows, width) = cur.dims2()?;
    let (nq, q_width) = queries.dims2()?;
    let n = match blocks {
        Some(b) => {
            let (b_rows, n, b_width) = b.dims3()?;
            if (b_rows, b_width) != (rows, width) {
                return Ok(None);
            }
            n
        }
        None => 0,
    };
    let all_f32 = [Some(cur), Some(queries), blocks]
        .into_iter()
        .flatten()
        .all(|t| t.dtype() == f32);
    if q_width != width || !all_f32 || !inference_vulkan::DepthMix::supports(n, nq) {
        return Ok(None);
    }
    let blocks = blocks.map(|b| b.contiguous()).transpose()?;
    let (cur, queries) = (cur.contiguous()?, queries.contiguous()?);
    let bb = blocks.as_ref().map(|b| bound(b, f32)).transpose()?;
    let (cb, qb) = (bound(&cur, f32)?, bound(&queries, f32)?);
    let device = cur.device().as_vulkan_device()?.clone();
    let count = rows * nq * width;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * 4)?),
        device: device.clone(),
        count,
        dtype: f32,
    };
    device
        .context
        .record(|r| {
            r.depth_mix(&inference_vulkan::DepthMix {
                rows,
                width,
                n,
                queries: nq,
                eps,
                blocks: bb.as_ref().map(|b| (&b.0, b.1)),
                cur: (&cb.0, cb.1),
                query: (&qb.0, qb.1),
                out: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, (rows, nq, width))))
}

pub(crate) fn row_norm(
    x: &Tensor,
    scale: Option<&Tensor>,
    mode: crate::vulkan::RowNormMode,
) -> Result<Option<Tensor>> {
    use crate::vulkan::RowNormMode as M;
    let f32 = DType::F32;
    let width = x.dim(crate::D::Minus1)?;
    let rows = x.elem_count() / width.max(1);
    if x.dtype() != f32 || !x.is_contiguous() || scale.is_some_and(|s| s.dtype() != f32) {
        return Ok(None);
    }
    let scale = scale.map(|s| s.contiguous()).transpose()?;
    let scale_rows = match &scale {
        Some(s) if s.dim(crate::D::Minus1)? != width => return Ok(None),
        Some(s) => s.elem_count() / width,
        None => 0,
    };
    let xb = bound(x, f32)?;
    let sb = scale.as_ref().map(|s| bound(s, f32)).transpose()?;
    let device = x.device().as_vulkan_device()?.clone();
    let count = rows * width;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * 4)?),
        device: device.clone(),
        count,
        dtype: f32,
    };
    let mode = match mode {
        M::Clip { threshold, eps } => inference_vulkan::RowNormMode::Clip { threshold, eps },
        M::Rms { eps } => inference_vulkan::RowNormMode::Rms { eps },
    };
    device
        .context
        .record(|r| {
            r.row_norm(&inference_vulkan::RowNorm {
                rows,
                width,
                mode,
                x: (&xb.0, xb.1),
                scale: sb.as_ref().map(|s| ((&s.0, s.1), scale_rows)),
                out: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, x.dims())))
}

pub(crate) fn short_conv_step(op: &crate::vulkan::ShortConvStep<'_>) -> Result<Tensor> {
    let (batch, channels) = op.x.dims2()?;
    let (_, pool_channels, hist) = op.pool.dims3()?;
    let f32 = DType::F32;
    let (xb, wb, pb, sb) = (
        bound(op.x, f32)?,
        bound(op.weight, f32)?,
        bound(op.pool, f32)?,
        bound(op.slots, DType::U32)?,
    );
    let heads = op
        .taps
        .map(|t| t.dims3())
        .transpose()?
        .map_or(0, |(_, h, _)| h);
    let taps = op.taps.map(|t| bound(t, f32)).transpose()?;
    let device = op.x.device().as_vulkan_device()?.clone();
    let count = batch * channels;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * 4)?),
        device: device.clone(),
        count,
        dtype: f32,
    };
    device
        .context
        .record(|r| {
            r.short_conv_step(&inference_vulkan::ShortConvStep {
                batch,
                channels,
                hist,
                pool_channels,
                channel_off: op.channel_off,
                heads,
                scale: op.scale,
                x: (&xb.0, xb.1),
                weight: (&wb.0, wb.1),
                taps: taps.as_ref().map(|t| (&t.0, t.1)),
                pool: (&pb.0, pb.1),
                slots: (&sb.0, sb.1),
                out: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    Ok(tensor_of(out, (batch, channels)))
}

// max(x, 0)^2 in one map, where `x`'s storage is an f32 Vulkan buffer the map reads
pub(crate) fn relu_sqr(x: &Tensor) -> Result<Option<Tensor>> {
    let out = match &*x.storage() {
        crate::Storage::Vulkan(s) if s.native(x.layout()) => {
            s.map_f32(MapOp::Relu2, x.layout(), None, [0.0; 2])?
        }
        _ => return Ok(None),
    };
    Ok(Some(tensor_of(out, x.dims())))
}

/// [`crate::vulkan::linear_half_weight`]'s kernel.
// an FP8 weight and its scale grid as the kernels bind them, or None where they don't take them
fn fp8_weight<'a>(
    w: &'a (Arc<Buffer>, usize),
    s: &'a (Arc<Buffer>, usize),
    (n, k): (usize, usize),
    block: [usize; 2],
    scales: &Tensor,
) -> Option<inference_vulkan::Fp8Weight<'a>> {
    let grid = scales.dims2().ok()?;
    let fits = k.is_multiple_of(inference_vulkan::FP8_COLS)
        && block[1].is_multiple_of(inference_vulkan::FP8_COLS)
        && w.1.is_multiple_of(inference_vulkan::FP8_COLS)
        && block[0] > 0
        && grid == (n.div_ceil(block[0]), k.div_ceil(block[1]));
    fits.then_some(inference_vulkan::Fp8Weight {
        w: &w.0,
        w_offset: w.1,
        scales: &s.0,
        s_offset: s.1,
        rows: n,
        cols: k,
        block,
        scale_cols: grid.1,
    })
}

pub(crate) fn fp8_mat_vec(
    x: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    block: [usize; 2],
) -> Result<Option<Tensor>> {
    let (n, k) = weight.dims2()?;
    let rows = x.elem_count() / k.max(1);
    let act = x.dtype();
    let half = half_of(act);
    if !(half.is_some() || act == DType::F32)
        || weight.dtype() != DType::F8E4M3
        || scales.dtype() != DType::F32
        || !x.is_contiguous()
        || !weight.is_contiguous()
        || !scales.is_contiguous()
        || x.dims().last() != Some(&k)
        || !x.device().is_vulkan()
        || !(1..=inference_vulkan::FP8_MATVEC_MAX_ROWS).contains(&rows)
    {
        return Ok(None);
    }
    let (xb, wb, sb) = (
        bound(x, act)?,
        bound(weight, DType::F8E4M3)?,
        bound(scales, DType::F32)?,
    );
    // the kernel reads x four values at a time
    if !xb.1.is_multiple_of(4) {
        return Ok(None);
    }
    let Some(fp8) = fp8_weight(&wb, &sb, (n, k), block, scales) else {
        return Ok(None);
    };
    let device = x.device().as_vulkan_device()?.clone();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(rows * n * act.size_in_bytes()))?),
        device: device.clone(),
        count: rows * n,
        dtype: act,
    };
    device
        .context
        .record(|r| {
            r.fp8_mat_vec(&inference_vulkan::Fp8MatVec {
                weight: fp8,
                x: &xb.0,
                x_offset: xb.1,
                x_rows: rows,
                y: &out.buffer,
                y_offset: 0,
                half,
            })
        })
        .map_err(vk_err)?;
    let mut dims = x.dims().to_vec();
    *dims.last_mut().expect("dims hold k") = n;
    Ok(Some(tensor_of(out, dims)))
}

pub(crate) fn fp8_dequantize(
    weight: &Tensor,
    scales: &Tensor,
    block: [usize; 2],
    dtype: DType,
) -> Result<Option<Tensor>> {
    let half = match dtype {
        DType::F32 => None,
        DType::BF16 => Some(inference_vulkan::Half::Bf16),
        DType::F16 => Some(inference_vulkan::Half::F16),
        _ => return Ok(None),
    };
    let (n, k) = weight.dims2()?;
    if weight.dtype() != DType::F8E4M3
        || scales.dtype() != DType::F32
        || !weight.is_contiguous()
        || !scales.is_contiguous()
        || !weight.device().is_vulkan()
    {
        return Ok(None);
    }
    let (wb, sb) = (bound(weight, DType::F8E4M3)?, bound(scales, DType::F32)?);
    let Some(fp8) = fp8_weight(&wb, &sb, (n, k), block, scales) else {
        return Ok(None);
    };
    let device = weight.device().as_vulkan_device()?.clone();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(n * k * dtype.size_in_bytes())?),
        device: device.clone(),
        count: n * k,
        dtype,
    };
    device
        .context
        .record(|r| {
            r.fp8_dequant(&inference_vulkan::Fp8Dequant {
                weight: fp8,
                out: &out.buffer,
                out_offset: 0,
                half,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, (n, k))))
}

pub(crate) fn afq_dequantize(
    w_q: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    (group, bits): (usize, usize),
    dtype: DType,
) -> Result<Option<Tensor>> {
    let (Some(&words), true) = (w_q.dims().last(), w_q.rank() >= 2) else {
        return Ok(None);
    };
    let inner = words * 32 / bits.max(1);
    let rows = w_q.elem_count() / words.max(1);
    let params = scales.dtype();
    let usable =
        |t: &Tensor, d: DType| t.dtype() == d && t.is_contiguous() && t.device().is_vulkan();
    if !(dtype == DType::F32 || half_of(dtype).is_some())
        || !(params == DType::F32 || half_of(params).is_some())
        || !inference_vulkan::AfqDequant::fits(bits, inner, group)
        || !usable(w_q, DType::U32)
        || !usable(scales, params)
        || !usable(biases, params)
        || scales.elem_count() != rows * inner / group
        || biases.elem_count() != scales.elem_count()
    {
        return Ok(None);
    }
    let (wb, sb, bb) = (
        bound(w_q, DType::U32)?,
        bound(scales, params)?,
        bound(biases, params)?,
    );
    let device = w_q.device().as_vulkan_device()?.clone();
    let n = rows * inner;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(n * dtype.size_in_bytes()))?),
        device: device.clone(),
        count: n,
        dtype,
    };
    device
        .context
        .record(|r| {
            r.afq_dequant(&inference_vulkan::AfqDequant {
                bits,
                group,
                rows,
                inner,
                w: &wb.0,
                w_offset: wb.1,
                scales: &sb.0,
                s_offset: sb.1,
                biases: &bb.0,
                b_offset: bb.1,
                params: half_of(params),
                out: &out.buffer,
                out_offset: 0,
                half: half_of(dtype),
            })
        })
        .map_err(vk_err)?;
    let mut dims = w_q.dims().to_vec();
    *dims.last_mut().expect("rank checked") = inner;
    Ok(Some(tensor_of(out, dims)))
}

fn quant_src_dtype(dtype: DType) -> Option<inference_vulkan::QuantizeSrcDType> {
    match dtype {
        DType::F32 => Some(inference_vulkan::QuantizeSrcDType::F32),
        DType::F16 => Some(inference_vulkan::QuantizeSrcDType::F16),
        DType::BF16 => Some(inference_vulkan::QuantizeSrcDType::Bf16),
        _ => None,
    }
}

pub(crate) fn afq_quantize(
    w: &Tensor,
    group_size: usize,
    bits: usize,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    let (Some(&cols), true) = (w.dims().last(), w.rank() >= 2) else {
        return Ok(None);
    };
    let Some(src_dtype) = quant_src_dtype(w.dtype()) else {
        return Ok(None);
    };
    if !w.device().is_vulkan()
        || !w.is_contiguous()
        || !matches!(bits, 2 | 3 | 4 | 6 | 8)
        || group_size == 0
        || !group_size.is_multiple_of(32)
        || !cols.is_multiple_of(group_size)
    {
        return Ok(None);
    }
    let (wb, w_offset) = bound(w, w.dtype())?;
    if w_offset != 0 {
        return Ok(None);
    }
    let total_elems = w.elem_count();
    let total_groups = total_elems / group_size;
    let w_q_count = (total_elems * bits) / 32;
    let device = w.device().as_vulkan_device()?.clone();
    let dtype = w.dtype();
    let w_q = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(w_q_count * 4))?),
        device: device.clone(),
        count: w_q_count,
        dtype: DType::U32,
    };
    let scales = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(total_groups * dtype.size_in_bytes()))?),
        device: device.clone(),
        count: total_groups,
        dtype,
    };
    let biases = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(total_groups * dtype.size_in_bytes()))?),
        device: device.clone(),
        count: total_groups,
        dtype,
    };
    device
        .context
        .record(|r| {
            r.afq_quantize(&inference_vulkan::AfqQuantize {
                src_dtype,
                bits,
                group_size,
                total_groups,
                src: &wb,
                w_q: &w_q.buffer,
                scales: &scales.buffer,
                biases: &biases.buffer,
            })
        })
        .map_err(vk_err)?;
    let mut wq_dims = w.dims().to_vec();
    *wq_dims.last_mut().expect("rank checked") = (cols * bits) / 32;
    let mut sb_dims = w.dims().to_vec();
    *sb_dims.last_mut().expect("rank checked") = cols / group_size;
    Ok(Some((
        tensor_of(w_q, wq_dims),
        tensor_of(scales, sb_dims.clone()),
        tensor_of(biases, sb_dims),
    )))
}

pub(crate) fn hqq_bitpack(wq: &Tensor, bits: usize) -> Result<Option<Tensor>> {
    if !wq.device().is_vulkan() || !wq.is_contiguous() || wq.rank() != 2 {
        return Ok(None);
    }
    let (rows, width) = (wq.dims()[0], wq.dims()[1]);
    let (src_dtype, out_dtype, step) = match bits {
        1 => (DType::U8, DType::U8, rows / 8),
        2 => (DType::U8, DType::U8, rows / 4),
        3 => (DType::U32, DType::I32, rows / 10),
        4 => (DType::U8, DType::U8, rows / 2),
        8 => (DType::U8, DType::U8, rows),
        _ => return Ok(None),
    };
    if step == 0 || wq.dtype() != src_dtype {
        return Ok(None);
    }
    let (src_buf, src_offset) = bound(wq, src_dtype)?;
    if src_offset != 0 {
        return Ok(None);
    }
    let device = wq.device().as_vulkan_device()?.clone();
    let out_count = step * width;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(out_count * out_dtype.size_in_bytes()))?),
        device: device.clone(),
        count: out_count,
        dtype: out_dtype,
    };
    device
        .context
        .record(|r| {
            r.hqq_bitpack(&inference_vulkan::HqqBitpack {
                bits,
                num_input_rows: rows,
                input_width: width,
                src: &src_buf,
                out: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, &[step, width])))
}

pub(crate) fn quantize_to_qtensor(
    tensor: &Tensor,
    dtype: crate::quantized::GgmlDType,
) -> Result<Option<crate::quantized::QTensor>> {
    use crate::quantized::GgmlDType;
    let Some(src_dtype) = quant_src_dtype(tensor.dtype()) else {
        return Ok(None);
    };
    if !tensor.device().is_vulkan() || !tensor.is_contiguous() {
        return Ok(None);
    }
    let elems = tensor.elem_count();
    let (src_buf, src_offset) = bound(tensor, tensor.dtype())?;
    if src_offset != 0 {
        return Ok(None);
    }
    let device = tensor.device().as_vulkan_device()?.clone();
    let block_kind = match dtype {
        GgmlDType::Q8_0 => Some(inference_vulkan::WeightQuantKind::Q8_0),
        GgmlDType::Q4_0 => Some(inference_vulkan::WeightQuantKind::Q4_0),
        GgmlDType::Q4_1 => Some(inference_vulkan::WeightQuantKind::Q4_1),
        GgmlDType::Q5_0 => Some(inference_vulkan::WeightQuantKind::Q5_0),
        GgmlDType::Q5_1 => Some(inference_vulkan::WeightQuantKind::Q5_1),
        _ => None,
    };
    let super_kind = match dtype {
        GgmlDType::Q4K => Some(inference_vulkan::SuperBlockQuantKind::Q4K),
        GgmlDType::Q5K => Some(inference_vulkan::SuperBlockQuantKind::Q5K),
        GgmlDType::Q6K => Some(inference_vulkan::SuperBlockQuantKind::Q6K),
        _ => None,
    };
    let ext_kind = match dtype {
        GgmlDType::Q2K => Some(inference_vulkan::ExtWeightQuantKind::Q2K),
        GgmlDType::Q3K => Some(inference_vulkan::ExtWeightQuantKind::Q3K),
        _ => None,
    };
    let (out, out_bytes) = if let Some(kind) = block_kind {
        if !elems.is_multiple_of(32) {
            return Ok(None);
        }
        let blocks = elems / 32;
        let out_bytes = blocks * kind.block_bytes();
        let out = Arc::new(device.buffer(word_bytes(out_bytes))?);
        device
            .context
            .record(|r| {
                r.quantize_weight(&inference_vulkan::QuantizeWeight {
                    kind,
                    src_dtype,
                    src: &src_buf,
                    out: &out,
                    blocks,
                })
            })
            .map_err(vk_err)?;
        (out, out_bytes)
    } else if let Some(kind) = super_kind {
        if !elems.is_multiple_of(256) {
            return Ok(None);
        }
        let supers = elems / 256;
        let out_bytes = supers * kind.block_bytes();
        let out = Arc::new(device.buffer(word_bytes(out_bytes))?);
        device
            .context
            .record(|r| {
                r.quantize_k_weight(&inference_vulkan::QuantizeKWeight {
                    kind,
                    src_dtype,
                    src: &src_buf,
                    out: &out,
                    supers,
                })
            })
            .map_err(vk_err)?;
        (out, out_bytes)
    } else if let Some(kind) = ext_kind {
        let block_size = kind.block_size();
        if !elems.is_multiple_of(block_size) {
            return Ok(None);
        }
        let blocks = elems / block_size;
        let out_bytes = blocks * kind.block_bytes();
        let out = Arc::new(device.buffer(word_bytes(out_bytes))?);
        device
            .context
            .record(|r| {
                r.quantize_ext_weight(&inference_vulkan::QuantizeExtWeight {
                    kind,
                    src_dtype,
                    src: &src_buf,
                    out: &out,
                    blocks,
                })
            })
            .map_err(vk_err)?;
        (out, out_bytes)
    } else {
        return Ok(None);
    };
    let storage = crate::quantized::QVulkanStorage::from_gpu(dtype, out_bytes, out, &device);
    let qt = crate::quantized::QTensor::new(
        crate::quantized::QStorage::Vulkan(storage),
        tensor.dims().to_vec(),
    )?;
    Ok(Some(qt))
}

pub(crate) fn hadamard_blocks(
    xs: &Tensor,
    signs: Option<&Tensor>,
    op: crate::vulkan::HadamardBlocks,
) -> Result<Tensor> {
    let width = xs.dim(crate::D::Minus1)?;
    let dtype = xs.dtype();
    let half = half_of(dtype);
    if half.is_none() && dtype != DType::F32 {
        crate::bail!("a Vulkan rotation does not take {dtype:?}");
    }
    if signs.is_some_and(|signs| signs.dims() != [width]) {
        crate::bail!("a rotation of {width} columns needs as many signs");
    }
    let xs = xs.contiguous()?;
    let x = bound(&xs, dtype)?;
    let signs = signs.map(|signs| bound(signs, DType::F32)).transpose()?;
    let device = xs.device().as_vulkan_device()?.clone();
    let count = xs.elem_count();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(count * dtype.size_in_bytes()))?),
        device: device.clone(),
        count,
        dtype,
    };
    device
        .context
        .record(|r| {
            r.hadamard_blocks(&inference_vulkan::HadamardBlocks {
                x: (&x.0, x.1),
                signs: signs.as_ref().map(|(buffer, offset)| (buffer, *offset)),
                out: &out.buffer,
                rows: count / width.max(1),
                width,
                block: op.block,
                heads: op.heads,
                unfold: op.unfold,
                half,
            })
        })
        .map_err(vk_err)?;
    Ok(tensor_of(out, xs.shape().clone()))
}

pub(crate) fn mxfp4_quantize(weight: &Tensor) -> Result<Option<Tensor>> {
    let Ok((n, k)) = weight.dims2() else {
        return Ok(None);
    };
    let Some(src_dtype) = quant_src_dtype(weight.dtype()) else {
        return Ok(None);
    };
    let blocks = n * (k / 32);
    // the encoder writes 16-bit words, so blocks of 17 bytes come in pairs
    if !weight.device().is_vulkan()
        || !weight.is_contiguous()
        || !k.is_multiple_of(32)
        || !blocks.is_multiple_of(2)
    {
        return Ok(None);
    }
    let (src_buf, src_offset) = bound(weight, weight.dtype())?;
    if src_offset != 0 {
        return Ok(None);
    }
    let device = weight.device().as_vulkan_device()?.clone();
    let kind = inference_vulkan::WeightQuantKind::Mxfp4;
    let count = blocks * kind.block_bytes();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(count))?),
        device: device.clone(),
        count,
        dtype: DType::U8,
    };
    device
        .context
        .record(|r| {
            r.quantize_weight(&inference_vulkan::QuantizeWeight {
                kind,
                src_dtype,
                src: &src_buf,
                out: &out.buffer,
                blocks,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, &[n, count / n.max(1)])))
}

pub(crate) fn bnb_dequantize(
    weight: &Tensor,
    absmax: &Tensor,
    code: &Tensor,
    (kind, blocksize): (crate::vulkan::BnbKind, usize),
    shape: &Shape,
    dtype: DType,
) -> Result<Option<Tensor>> {
    let half = match dtype {
        DType::F32 => None,
        DType::BF16 => Some(Half::Bf16),
        DType::F16 => Some(Half::F16),
        _ => return Ok(None),
    };
    let kind = match kind {
        crate::vulkan::BnbKind::Int8 => inference_vulkan::BnbKind::Int8,
        crate::vulkan::BnbKind::Fp4 => inference_vulkan::BnbKind::Fp4,
        crate::vulkan::BnbKind::Nf4 => inference_vulkan::BnbKind::Nf4,
    };
    let n = weight.elem_count() * kind.per_byte();
    let usable =
        |t: &Tensor, d: DType| t.dtype() == d && t.is_contiguous() && t.device().is_vulkan();
    if n != shape.elem_count()
        || !inference_vulkan::BnbDequant::fits(kind, n, blocksize)
        || !usable(weight, DType::U8)
        || !usable(absmax, DType::F32)
        || !usable(code, DType::F32)
        || absmax.elem_count() < n.div_ceil(blocksize)
        || (kind == inference_vulkan::BnbKind::Int8 && code.elem_count() < 256)
    {
        return Ok(None);
    }
    let (wb, ab, cb) = (
        bound(weight, DType::U8)?,
        bound(absmax, DType::F32)?,
        bound(code, DType::F32)?,
    );
    if !wb.1.is_multiple_of(4) {
        return Ok(None);
    }
    let device = weight.device().as_vulkan_device()?.clone();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(n * dtype.size_in_bytes())?),
        device: device.clone(),
        count: n,
        dtype,
    };
    device
        .context
        .record(|r| {
            r.bnb_dequant(&inference_vulkan::BnbDequant {
                kind,
                w: &wb.0,
                w_offset: wb.1,
                absmax: &ab.0,
                a_offset: ab.1,
                code: &cb.0,
                c_offset: cb.1,
                n,
                blocksize,
                out: &out.buffer,
                out_offset: 0,
                half,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, shape.clone())))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fv510_rotate_f32(
    src: &Tensor,
    signs: &Tensor,
    q_mat: &Tensor,
    num_rows: usize,
    in_features: usize,
    had_size: usize,
    q_size: usize,
) -> Result<Option<Tensor>> {
    let in_padded = had_size * q_size;
    if in_padded > inference_vulkan::FV510_ROTATE_MAX_PADDED || !src.device().is_vulkan() {
        return Ok(None);
    }
    let src = src.to_dtype(DType::F32)?.contiguous()?;
    let (sb, sgb, qb) = (
        bound(&src, DType::F32)?,
        bound(signs, DType::F32)?,
        bound(q_mat, DType::F32)?,
    );
    let device = src.device().as_vulkan_device()?.clone();
    let count = num_rows * in_padded;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(count * 4))?),
        device: device.clone(),
        count,
        dtype: DType::F32,
    };
    device
        .context
        .record(|r| {
            r.fv510_rotate(&inference_vulkan::Fv510Rotate {
                src: &sb.0,
                src_offset: sb.1,
                signs: &sgb.0,
                signs_offset: sgb.1,
                q_mat: &qb.0,
                q_offset: qb.1,
                dst: &out.buffer,
                dst_offset: 0,
                num_rows,
                in_features,
                had_size,
                q_size,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, vec![num_rows, in_padded])))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fv510_tb_gemv_f32(
    x_rot: &Tensor,
    tiles: &Tensor,
    alphas: &Tensor,
    lut: &Tensor,
    num_rows: usize,
    rows: usize,
    in_padded: usize,
    rate: u8,
) -> Result<Option<Tensor>> {
    if !x_rot.device().is_vulkan() {
        return Ok(None);
    }
    let (xb, tb, ab, lb) = (
        bound(x_rot, DType::F32)?,
        bound(tiles, DType::U8)?,
        bound(alphas, DType::F32)?,
        bound(lut, DType::U8)?,
    );
    if !lb.1.is_multiple_of(4) {
        return Ok(None);
    }
    let device = x_rot.device().as_vulkan_device()?.clone();
    let count = num_rows * rows;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(count * 4))?),
        device: device.clone(),
        count,
        dtype: DType::F32,
    };
    device
        .context
        .record(|r| {
            r.fv510_tb_gemv(&inference_vulkan::Fv510TbGemv {
                x_rot: &xb.0,
                x_offset: xb.1,
                tiles: &tb.0,
                tiles_byte_offset: tb.1,
                alphas: &ab.0,
                alphas_offset: ab.1,
                lut: &lb.0,
                lut_word_offset: lb.1 / 4,
                out: &out.buffer,
                out_offset: 0,
                num_rows,
                rows,
                in_padded,
                rate: usize::from(rate),
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, vec![num_rows, rows])))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fv510_tb_dequant_f32(
    tiles: &Tensor,
    alphas: &Tensor,
    lut: &Tensor,
    rows: usize,
    in_padded: usize,
    rate: u8,
) -> Result<Option<Tensor>> {
    if !tiles.device().is_vulkan() {
        return Ok(None);
    }
    let (tb, ab, lb) = (
        bound(tiles, DType::U8)?,
        bound(alphas, DType::F32)?,
        bound(lut, DType::U8)?,
    );
    if !lb.1.is_multiple_of(4) {
        return Ok(None);
    }
    let device = tiles.device().as_vulkan_device()?.clone();
    let count = rows * in_padded;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(count * 4))?),
        device: device.clone(),
        count,
        dtype: DType::F32,
    };
    device
        .context
        .record(|r| {
            r.fv510_tb_dequant(&inference_vulkan::Fv510TbDequant {
                tiles: &tb.0,
                tiles_byte_offset: tb.1,
                alphas: &ab.0,
                alphas_offset: ab.1,
                lut: &lb.0,
                lut_word_offset: lb.1 / 4,
                out: &out.buffer,
                out_offset: 0,
                rows,
                in_padded,
                rate: usize::from(rate),
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, vec![rows, in_padded])))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fv510_tb_gather_gemv_f32(
    x_rot: &Tensor,
    indices: &Tensor,
    tiles: &Tensor,
    rates: &Tensor,
    expert_offsets: &Tensor,
    alphas: &Tensor,
    lut: &Tensor,
    bias: Option<&Tensor>,
    total_pairs: usize,
    num_experts: usize,
    out_features: usize,
    in_padded: usize,
    topk: usize,
    x_has_topk: bool,
) -> Result<Option<Tensor>> {
    if !x_rot.device().is_vulkan() {
        return Ok(None);
    }
    let indices = indices.to_dtype(DType::U32)?.contiguous()?;
    let bias_f32 = bias
        .map(|b| b.to_dtype(DType::F32)?.contiguous())
        .transpose()?;
    let (xb, ib, tb, rb, ob, ab, lb) = (
        bound(x_rot, DType::F32)?,
        bound(&indices, DType::U32)?,
        bound(tiles, DType::U8)?,
        bound(rates, DType::U8)?,
        bound(expert_offsets, DType::U32)?,
        bound(alphas, DType::F32)?,
        bound(lut, DType::U8)?,
    );
    if !lb.1.is_multiple_of(4) {
        return Ok(None);
    }
    let bb = bias_f32
        .as_ref()
        .map(|b| bound(b, DType::F32))
        .transpose()?;
    let device = x_rot.device().as_vulkan_device()?.clone();
    let count = total_pairs * out_features;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(count * 4))?),
        device: device.clone(),
        count,
        dtype: DType::F32,
    };
    if total_pairs >= 32 && num_experts > 0 {
        let counts_scratch = Arc::new(device.buffer(word_bytes(num_experts * 4))?);
        let offsets_scratch = Arc::new(device.buffer(word_bytes((num_experts + 1) * 4))?);
        let sorted_pairs_scratch = Arc::new(device.buffer(word_bytes(total_pairs * 4))?);
        device
            .context
            .record(|r| {
                r.fv510_tb_grouped_gemm(&inference_vulkan::Fv510TbGroupedGemm {
                    x_rot: &xb.0,
                    x_offset: xb.1,
                    indices: &ib.0,
                    indices_offset: ib.1,
                    counts_scratch: &counts_scratch,
                    offsets_scratch: &offsets_scratch,
                    sorted_pairs_scratch: &sorted_pairs_scratch,
                    tiles: &tb.0,
                    tiles_byte_offset: tb.1,
                    rates: &rb.0,
                    rates_byte_offset: rb.1,
                    expert_offsets: &ob.0,
                    offsets_offset: ob.1,
                    alphas: &ab.0,
                    alphas_offset: ab.1,
                    lut: &lb.0,
                    lut_word_offset: lb.1 / 4,
                    bias: bb.as_ref().map(|(buf, off)| (buf, *off)),
                    out: &out.buffer,
                    out_offset: 0,
                    total_pairs,
                    num_experts,
                    out_features,
                    in_padded,
                    topk,
                    x_has_topk,
                })
            })
            .map_err(vk_err)?;
    } else {
        device
            .context
            .record(|r| {
                r.fv510_tb_gather_gemv(&inference_vulkan::Fv510TbGatherGemv {
                    x_rot: &xb.0,
                    x_offset: xb.1,
                    indices: &ib.0,
                    indices_offset: ib.1,
                    tiles: &tb.0,
                    tiles_byte_offset: tb.1,
                    rates: &rb.0,
                    rates_byte_offset: rb.1,
                    expert_offsets: &ob.0,
                    offsets_offset: ob.1,
                    alphas: &ab.0,
                    alphas_offset: ab.1,
                    lut: &lb.0,
                    lut_word_offset: lb.1 / 4,
                    bias: bb.as_ref().map(|(buf, off)| (buf, *off)),
                    out: &out.buffer,
                    out_offset: 0,
                    total_pairs,
                    out_features,
                    in_padded,
                    topk,
                    x_has_topk,
                })
            })
            .map_err(vk_err)?;
    }
    Ok(Some(tensor_of(out, vec![total_pairs, out_features])))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn neutrino_nf_gemv_f32(
    x_rot: &Tensor,
    nf_data: &Tensor,
    nf_table: &Tensor,
    num_rows: usize,
    rows: usize,
    cols: usize,
    groups: usize,
    stride: usize,
    group_size: usize,
    bits: usize,
) -> Result<Option<Tensor>> {
    if !x_rot.device().is_vulkan() {
        return Ok(None);
    }
    let (xb, db, tb) = (
        bound(x_rot, DType::F32)?,
        bound(nf_data, DType::U32)?,
        bound(nf_table, DType::U32)?,
    );
    let device = x_rot.device().as_vulkan_device()?.clone();
    let count = num_rows * rows;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(count * 4))?),
        device: device.clone(),
        count,
        dtype: DType::F32,
    };
    device
        .context
        .record(|r| {
            r.neutrino_nf_gemv(&inference_vulkan::NeutrinoNfGemv {
                x_rot: &xb.0,
                x_offset: xb.1,
                nf_data: &db.0,
                data_offset: db.1,
                nf_table: &tb.0,
                table_offset: tb.1,
                out: &out.buffer,
                out_offset: 0,
                num_rows,
                rows,
                cols,
                groups,
                stride,
                group_size,
                bits,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, vec![num_rows, rows])))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn neutrino_nf_dequant_f32(
    nf_data: &Tensor,
    nf_table: &Tensor,
    rows: usize,
    cols: usize,
    groups: usize,
    stride: usize,
    group_size: usize,
    bits: usize,
) -> Result<Option<Tensor>> {
    if !nf_data.device().is_vulkan() {
        return Ok(None);
    }
    let (db, tb) = (bound(nf_data, DType::U32)?, bound(nf_table, DType::U32)?);
    let device = nf_data.device().as_vulkan_device()?.clone();
    let count = rows * cols;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(count * 4))?),
        device: device.clone(),
        count,
        dtype: DType::F32,
    };
    device
        .context
        .record(|r| {
            r.neutrino_nf_dequant(&inference_vulkan::NeutrinoNfDequant {
                nf_data: &db.0,
                data_offset: db.1,
                nf_table: &tb.0,
                table_offset: tb.1,
                out: &out.buffer,
                out_offset: 0,
                rows,
                cols,
                groups,
                stride,
                group_size,
                bits,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, vec![rows, cols])))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn neutrino_head_gather_f32(
    y4: &Tensor,
    y3: &Tensor,
    y_tail: &Tensor,
    y_rest: &Tensor,
    nf_pos: &Tensor,
    num_rows: usize,
    vocab: usize,
    n4: usize,
    n3: usize,
    n_tail: usize,
    n_rest: usize,
) -> Result<Option<Tensor>> {
    if !y4.device().is_vulkan() {
        return Ok(None);
    }
    let (b4, b3, bt, br, bp) = (
        bound(y4, DType::F32)?,
        bound(y3, DType::F32)?,
        bound(y_tail, DType::F32)?,
        bound(y_rest, DType::F32)?,
        bound(nf_pos, DType::U32)?,
    );
    let device = y4.device().as_vulkan_device()?.clone();
    let count = num_rows * vocab;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(count * 4))?),
        device: device.clone(),
        count,
        dtype: DType::F32,
    };
    device
        .context
        .record(|r| {
            r.neutrino_head_gather(&inference_vulkan::NeutrinoHeadGather {
                y4: &b4.0,
                y4_offset: b4.1,
                y3: &b3.0,
                y3_offset: b3.1,
                y_tail: &bt.0,
                y_tail_offset: bt.1,
                y_rest: &br.0,
                y_rest_offset: br.1,
                nf_pos: &bp.0,
                pos_offset: bp.1,
                out: &out.buffer,
                out_offset: 0,
                num_rows,
                vocab,
                n4,
                n3,
                n_tail,
                n_rest,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, vec![num_rows, vocab])))
}

pub(crate) fn pack_nibbles(codes: &Tensor) -> Result<Option<Tensor>> {
    let (rows, cols) = codes.dims2()?;
    let count = rows / 2 * cols;
    if codes.dtype() != DType::F32
        || !codes.is_contiguous()
        || !codes.device().is_vulkan()
        || !rows.is_multiple_of(2)
        || !count.is_multiple_of(E4M3_WORD)
    {
        return Ok(None);
    }
    let cb = bound(codes, DType::F32)?;
    let device = codes.device().as_vulkan_device()?.clone();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count)?),
        device: device.clone(),
        count,
        dtype: DType::U8,
    };
    device
        .context
        .record(|r| r.to_nibbles((&cb.0, cb.1), count, &out.buffer))
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, (rows / 2, cols))))
}

pub(crate) fn hqq_dequantize(
    codes: &Tensor,
    scales: &Tensor,
    zeros: &Tensor,
    bits: usize,
) -> Result<Option<Tensor>> {
    let (rows, cols) = codes.dims2()?;
    let dtype = scales.dtype();
    let half = match dtype {
        DType::F32 => None,
        DType::BF16 => Some(Half::Bf16),
        DType::F16 => Some(Half::F16),
        _ => return Ok(None),
    };
    let usable =
        |t: &Tensor, d: DType| t.dtype() == d && t.is_contiguous() && t.device().is_vulkan();
    if !inference_vulkan::HqqDequant::fits(bits, cols)
        || !usable(codes, DType::U8)
        || !usable(scales, dtype)
        || !usable(zeros, dtype)
        || scales.elem_count() != cols
        || zeros.elem_count() != cols
    {
        return Ok(None);
    }
    let (wb, sb, zb) = (
        bound(codes, DType::U8)?,
        bound(scales, dtype)?,
        bound(zeros, dtype)?,
    );
    if !wb.1.is_multiple_of(4) {
        return Ok(None);
    }
    let out_rows = rows * (8 / bits);
    let device = codes.device().as_vulkan_device()?.clone();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(out_rows * cols * dtype.size_in_bytes())?),
        device: device.clone(),
        count: out_rows * cols,
        dtype,
    };
    device
        .context
        .record(|r| {
            r.hqq_dequant(&inference_vulkan::HqqDequant {
                bits,
                w: &wb.0,
                w_offset: wb.1,
                rows,
                cols,
                scales: &sb.0,
                s_offset: sb.1,
                zeros: &zb.0,
                z_offset: zb.1,
                out: &out.buffer,
                out_offset: 0,
                half,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, (out_rows, cols))))
}

pub(crate) fn linear_half_weight(x: &Tensor, weight: &Tensor) -> Result<Option<Tensor>> {
    let (n, k) = weight.dims2()?;
    let Some(half) = half_of(weight.dtype()) else {
        return Ok(None);
    };
    if x.dtype() != DType::F32
        || !x.is_contiguous()
        || !weight.is_contiguous()
        || x.dims().last() != Some(&k)
        || !x.device().is_vulkan()
    {
        return Ok(None);
    }
    let rows = x.elem_count() / k.max(1);
    let (xb, wb) = (bound(x, DType::F32)?, bound(weight, weight.dtype())?);
    let device = x.device().as_vulkan_device()?.clone();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(rows * n * 4)?),
        device: device.clone(),
        count: rows * n,
        dtype: DType::F32,
    };
    // the weight's (n, k) rows are b's columns: b (k x n) has unit stride along k
    let recorded = device
        .context
        .record(|r| {
            let op = MatMul {
                batch: 1,
                m: rows,
                n,
                k,
                a: MatOperand {
                    buffer: &xb.0,
                    offset: xb.1,
                    batch_stride: 0,
                    row_stride: k,
                    col_stride: 1,
                },
                b: MatOperand {
                    buffer: &wb.0,
                    offset: wb.1,
                    batch_stride: 0,
                    row_stride: 1,
                    col_stride: k,
                },
                out: &out.buffer,
            };
            // few rows on the dot kernels (either half), more on the matrix cores' f16-weight tiles
            Ok(r.matmul_f32_half_b_dot(&op, half)?
                || half == Half::F16 && r.matmul_f32_half_b(&op)?)
        })
        .map_err(vk_err)?;
    if !recorded {
        return Ok(None);
    }
    let mut dims = x.dims().to_vec();
    *dims.last_mut().expect("dims hold k") = n;
    Ok(Some(tensor_of(out, dims)))
}

/// [`crate::vulkan::add_rms_norm`]'s and [`crate::vulkan::residual_then_rms_norm`]'s kernel: `None` unless every
/// tensor is contiguous f32 on Vulkan and the rows a decode's.
pub(crate) fn add_rms_norm(
    x: &Tensor,
    residual: &Tensor,
    pre: Option<(&Tensor, f32)>,
    scale: Option<&Tensor>,
    weight: &Tensor,
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    // every operand f32, or every one bf16
    let dtype = x.dtype();
    let on_vulkan = |t: &Tensor| t.device().is_vulkan() && t.dtype() == dtype && t.is_contiguous();
    let Some(&cols) = x.dims().last() else {
        return Ok(None);
    };
    let rows = x.elem_count() / cols.max(1);
    if !matches!(dtype, DType::F32 | DType::BF16)
        || !(on_vulkan(x) && on_vulkan(residual) && on_vulkan(weight))
        || pre.is_some_and(|(w, _)| !on_vulkan(w) || w.elem_count() != cols)
        || scale.is_some_and(|s| !on_vulkan(s) || s.elem_count() != 1)
        || residual.dims() != x.dims()
        || weight.elem_count() != cols
        || !inference_vulkan::AddRmsNorm::fits(rows, cols)
    {
        return Ok(None);
    }
    let (xb, rb, wb) = (
        bound(x, dtype)?,
        bound(residual, dtype)?,
        bound(weight, dtype)?,
    );
    let pre = pre
        .map(|(w, eps)| Ok::<_, crate::Error>((bound(w, dtype)?, eps)))
        .transpose()?;
    let scale = scale.map(|s| bound(s, dtype)).transpose()?;
    let device = x.device().as_vulkan_device()?.clone();
    let count = x.elem_count();
    let storage = || -> Result<VulkanStorage> {
        Ok(VulkanStorage {
            buffer: Arc::new(device.buffer(count * dtype.size_in_bytes())?),
            device: device.clone(),
            count,
            dtype,
        })
    };
    let (sum, out) = (storage()?, storage()?);
    device
        .context
        .record(|r| {
            r.add_rms_norm(&inference_vulkan::AddRmsNorm {
                rows,
                cols,
                eps,
                x: (&xb.0, xb.1),
                residual: (&rb.0, rb.1),
                alpha: (&wb.0, wb.1),
                pre: pre.as_ref().map(|((b, at), eps)| ((b, *at), *eps)),
                scale: scale.as_ref().map(|(b, at)| (b, *at)),
                sum: &sum.buffer,
                out: &out.buffer,
                bf16: dtype == DType::BF16,
            })
        })
        .map_err(vk_err)?;
    Ok(Some((tensor_of(sum, x.dims()), tensor_of(out, x.dims()))))
}

pub(crate) fn gated_rmsnorm(
    x: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    eps: f32,
    group_size: usize,
    order: crate::vulkan::GatedNorm,
) -> Result<Tensor> {
    let width = x.dim(crate::D::Minus1)?;
    if gate.dims() != x.dims()
        || weight.elem_count() != width
        || group_size == 0
        || width % group_size != 0
    {
        crate::bail!(
            "gated RMSNorm of x {:?}, gate {:?}, weight {:?}, groups of {group_size}",
            x.dims(),
            gate.dims(),
            weight.dims()
        );
    }
    // every operand x's dtype, f32 or bf16
    let dtype = x.dtype();
    let (x, gate, weight) = (x.contiguous()?, gate.contiguous()?, weight.contiguous()?);
    let (xb, gb, wb) = (
        bound(&x, dtype)?,
        bound(&gate, dtype)?,
        bound(&weight, dtype)?,
    );
    let device = x.device().as_vulkan_device()?.clone();
    let count = x.elem_count();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * dtype.size_in_bytes())?),
        device: device.clone(),
        count,
        dtype,
    };
    device
        .context
        .record(|r| {
            r.gated_rmsnorm(&inference_vulkan::GatedRmsNorm {
                rows: count / width,
                groups: width / group_size,
                group_size,
                eps,
                norm_first: !matches!(order, crate::vulkan::GatedNorm::Mamba2),
                sigmoid: matches!(order, crate::vulkan::GatedNorm::NormThenSigmoid),
                x: (&xb.0, xb.1),
                gate: (&gb.0, gb.1),
                weight: (&wb.0, wb.1),
                out: &out.buffer,
                bf16: dtype == DType::BF16,
            })
        })
        .map_err(vk_err)?;
    Ok(tensor_of(out, x.dims()))
}

// the op and its two parameters; None where only the elementwise kernel has it (not the matvecs ending in a GLU)
fn glu_op(act: crate::vulkan::GluAct) -> Option<(MapOp, [f32; 2])> {
    use crate::vulkan::GluAct as G;
    Some(match act {
        G::Silu => (MapOp::SiluMul, [0.0; 2]),
        G::Gelu => (MapOp::GeluMul, [0.0; 2]),
        G::Relu => (MapOp::ReluMul, [0.0; 2]),
        G::GeluErf => (MapOp::GeluErfMul, [0.0; 2]),
        G::Sigmoid => (MapOp::SigmoidMul, [0.0; 2]),
        G::SoftcapSilu { gate, up } => (MapOp::SoftcapSiluMul, [gate as f32, up as f32]),
        G::ClampedSilu { .. } => return None,
    })
}

pub(crate) fn glu(a: &Tensor, b: &Tensor, act: crate::vulkan::GluAct) -> Result<Option<Tensor>> {
    if a.dims() != b.dims() || !computed(a.dtype()) || b.dtype() != a.dtype() {
        return Ok(None);
    }
    let Some((op, params)) = glu_op(act) else {
        return Ok(None);
    };
    let (a_storage, a_l) = a.storage_and_layout();
    let (b_storage, b_l) = b.storage_and_layout();
    let (crate::Storage::Vulkan(a_vk), crate::Storage::Vulkan(b_vk)) = (&*a_storage, &*b_storage)
    else {
        return Ok(None);
    };
    if !a_vk.native(a_l) {
        return Ok(None);
    }
    let out = a_vk.map_f32(op, a_l, Some((b_vk, b_l)), params)?;
    Ok(Some(tensor_of(out, a.dims())))
}

pub(crate) fn moe_router(route: &crate::vulkan::Route<'_>) -> Result<(Tensor, Tensor)> {
    use crate::vulkan::RouterFn as F;
    let (tokens, experts) = route.logits.dims2()?;
    let logits_bf16 = route.logits.dtype() == DType::BF16;
    let logits = bound(
        route.logits,
        if logits_bf16 { DType::BF16 } else { DType::F32 },
    )?;
    let bias = route
        .selection_bias
        .map(|b| bound(b, DType::F32))
        .transpose()?;
    if bias.as_ref().is_some_and(|b| b.1 != 0) {
        crate::bail!("the router reads its selection bias from its buffer's start");
    }
    let device = route.logits.device().as_vulkan_device()?.clone();
    let count = tokens * route.top_k;
    let storage = |dtype| -> Result<VulkanStorage> {
        Ok(VulkanStorage {
            buffer: Arc::new(device.buffer(count * 4)?),
            device: device.clone(),
            count,
            dtype,
        })
    };
    let (values, indices) = (storage(DType::F32)?, storage(DType::U32)?);
    let to_fn = |f: F| match f {
        F::Raw => inference_vulkan::RouterFn::Raw,
        F::Softmax => inference_vulkan::RouterFn::Softmax,
        F::Sigmoid => inference_vulkan::RouterFn::Sigmoid,
    };
    device
        .context
        .record(|r| {
            r.moe_router(&inference_vulkan::Router {
                tokens,
                experts,
                top_k: route.top_k,
                score_fn: to_fn(route.score_fn),
                weight_fn: to_fn(route.weight_fn),
                renormalize: route.renormalize,
                norm_min: route.norm_min,
                output_scale: route.output_scale,
                clip: route.clip,
                logits: (&logits.0, logits.1),
                bias: bias.as_ref().map(|b| &b.0),
                values: &values.buffer,
                indices: &indices.buffer,
                logits_bf16,
            })
        })
        .map_err(vk_err)?;
    let shape = (tokens, route.top_k);
    Ok((tensor_of(values, shape), tensor_of(indices, shape)))
}

pub(crate) fn block_type(kind: crate::vulkan::BlockKind) -> BlockType {
    use crate::vulkan::BlockKind as K;
    match kind {
        K::Q8_0 => BlockType::Q8_0,
        K::Q5_0 => BlockType::Q5_0,
        K::Q4_0 => BlockType::Q4_0,
        K::Q4_1 => BlockType::Q4_1,
        K::Q5_1 => BlockType::Q5_1,
        K::Q4K => BlockType::Q4K,
        K::Q5K => BlockType::Q5K,
        K::Q6K => BlockType::Q6K,
        K::Iq4Xs => BlockType::IQ4XS,
        K::Iq3S => BlockType::IQ3S,
        K::Q3K => BlockType::Q3K,
        K::Q2K => BlockType::Q2K,
        K::Q8K => BlockType::Q8K,
        K::Mxfp4 => BlockType::MXFP4,
        K::Iq4Nl => BlockType::IQ4NL,
        K::Iq4Ks => BlockType::IQ4KS,
        K::Nvfp4 => BlockType::NVFP4,
        K::Iq2Xxs => BlockType::IQ2XXS,
        K::Iq2Xs => BlockType::IQ2XS,
        K::Iq2S => BlockType::IQ2S,
        K::Iq3Xxs => BlockType::IQ3XXS,
        K::Iq1S => BlockType::IQ1S,
        K::Iq1M => BlockType::IQ1M,
        K::Iq2K => BlockType::IQ2K,
        K::Iq3K => BlockType::IQ3K,
        K::Iq4K => BlockType::IQ4K,
        K::Iq2Ks => BlockType::IQ2KS,
        K::Iq3Ks => BlockType::IQ3KS,
        K::Iq4Kss => BlockType::IQ4KSS,
        K::Iq2Kl => BlockType::IQ2KL,
        K::Iq1Kt => BlockType::IQ1KT,
        K::Iq2Kt => BlockType::IQ2KT,
        K::Iq3Kt => BlockType::IQ3KT,
        K::Iq4Kt => BlockType::IQ4KT,
        K::Iq5K => BlockType::IQ5K,
        K::Iq6K => BlockType::IQ6K,
        K::Iq5Ks => BlockType::IQ5KS,
        K::Tq1_0 => BlockType::TQ1_0,
        K::Tq2_0 => BlockType::TQ2_0,
        K::Q1_0 => BlockType::Q1_0,
        K::Q2_0 => BlockType::Q2_0,
        K::Ptq1_0 => BlockType::PTQ1_0,
    }
}

pub(crate) fn block_kind(ty: BlockType) -> crate::vulkan::BlockKind {
    use crate::vulkan::BlockKind as K;
    match ty {
        BlockType::Q8_0 => K::Q8_0,
        BlockType::Q5_0 => K::Q5_0,
        BlockType::Q4_0 => K::Q4_0,
        BlockType::Q4_1 => K::Q4_1,
        BlockType::Q5_1 => K::Q5_1,
        BlockType::Q4K => K::Q4K,
        BlockType::Q5K => K::Q5K,
        BlockType::Q6K => K::Q6K,
        BlockType::IQ4XS => K::Iq4Xs,
        BlockType::IQ3S => K::Iq3S,
        BlockType::Q3K => K::Q3K,
        BlockType::Q2K => K::Q2K,
        BlockType::Q8K => K::Q8K,
        BlockType::MXFP4 => K::Mxfp4,
        BlockType::IQ4NL => K::Iq4Nl,
        BlockType::IQ4KS => K::Iq4Ks,
        BlockType::NVFP4 => K::Nvfp4,
        BlockType::IQ2XXS => K::Iq2Xxs,
        BlockType::IQ2XS => K::Iq2Xs,
        BlockType::IQ2S => K::Iq2S,
        BlockType::IQ3XXS => K::Iq3Xxs,
        BlockType::IQ1S => K::Iq1S,
        BlockType::IQ1M => K::Iq1M,
        BlockType::IQ2K => K::Iq2K,
        BlockType::IQ3K => K::Iq3K,
        BlockType::IQ4K => K::Iq4K,
        BlockType::IQ2KS => K::Iq2Ks,
        BlockType::IQ3KS => K::Iq3Ks,
        BlockType::IQ4KSS => K::Iq4Kss,
        BlockType::IQ2KL => K::Iq2Kl,
        BlockType::IQ1KT => K::Iq1Kt,
        BlockType::IQ2KT => K::Iq2Kt,
        BlockType::IQ3KT => K::Iq3Kt,
        BlockType::IQ4KT => K::Iq4Kt,
        BlockType::IQ5K => K::Iq5K,
        BlockType::IQ6K => K::Iq6K,
        BlockType::IQ5KS => K::Iq5Ks,
        BlockType::TQ1_0 => K::Tq1_0,
        BlockType::TQ2_0 => K::Tq2_0,
        BlockType::Q1_0 => K::Q1_0,
        BlockType::Q2_0 => K::Q2_0,
        BlockType::PTQ1_0 => K::Ptq1_0,
    }
}

// an MXFP4 block in a GGUF file: its E8M0 scale byte and 16 bytes of nibbles
const MXFP4_FILE_BLOCK_BYTES: usize = 17;

// a row of `cols` values of `ty` as a GGUF file stores it
fn file_row_bytes(ty: BlockType, cols: usize) -> usize {
    let blocks = cols / ty.block_values();
    match ty {
        BlockType::MXFP4 => blocks * MXFP4_FILE_BLOCK_BYTES,
        _ => ty.row_scale_bytes() + blocks * ty.block_bytes(),
    }
}

// `bytes` of `kind` blocks, `(experts, rows, cols)`, as the file stores them, in the layout the kernels read
fn uploaded_blocks(
    kind: crate::vulkan::BlockKind,
    (experts, rows, cols): (usize, usize, usize),
    bytes: &[u8],
) -> Result<std::borrow::Cow<'_, [u8]>> {
    let ty = block_type(kind);
    if !cols.is_multiple_of(ty.block_values())
        || bytes.len() != experts * rows * file_row_bytes(ty, cols)
    {
        crate::bail!(
            "{kind:?} ({experts}, {rows}, {cols}) does not take {} bytes",
            bytes.len()
        );
    }
    Ok(match ty {
        // the scale byte padded to two, so every block and its nibble words start on a u16
        BlockType::MXFP4 => {
            let mut widened = Vec::with_capacity(experts * ty.matrix_bytes(rows, cols));
            for block in bytes.as_chunks::<MXFP4_FILE_BLOCK_BYTES>().0 {
                widened.extend_from_slice(&[block[0], 0]);
                widened.extend_from_slice(&block[1..]);
            }
            widened.into()
        }
        BlockType::IQ4KS => inference_vulkan::iq4_ks_groups(bytes, experts, rows, cols).into(),
        _ => bytes.into(),
    })
}

// `buffer`'s blocks as the file stores them, `uploaded_blocks` undone; IQ4_KS's regrouped scales are not
pub(crate) fn block_weight_file_bytes(
    buffer: &Buffer,
    kind: crate::vulkan::BlockKind,
    (experts, rows, cols): (usize, usize, usize),
) -> Result<Vec<u8>> {
    let ty = block_type(kind);
    let uploaded = buffer.read().map_err(vk_err)?;
    let bytes: Vec<u8> = match ty {
        BlockType::MXFP4 => uploaded
            .as_chunks::<{ MXFP4_FILE_BLOCK_BYTES + 1 }>()
            .0
            .iter()
            .flat_map(|block| std::iter::once(block[0]).chain(block[2..].iter().copied()))
            .collect(),
        BlockType::IQ4KS => {
            crate::bail!("{kind:?} blocks on Vulkan are uploaded regrouped, not read back")
        }
        _ => uploaded,
    };
    let expected = experts * rows * file_row_bytes(ty, cols);
    if bytes.len() != expected {
        crate::bail!(
            "{kind:?} ({experts}, {rows}, {cols}) read back {} bytes, not {expected}",
            bytes.len()
        );
    }
    Ok(bytes)
}

// `bytes` of `kind` blocks, `(experts, rows, cols)`, in `device`'s memory
pub(crate) fn block_weight(
    device: &crate::Device,
    kind: crate::vulkan::BlockKind,
    dims: (usize, usize, usize),
    bytes: &[u8],
) -> Result<Arc<Buffer>> {
    let uploaded = uploaded_blocks(kind, dims, bytes)?;
    device.as_vulkan_device()?.weight_copy(&uploaded)
}

// one expert's bytes in a stack of `(experts, rows, cols)` blocks as uploaded
fn expert_block_bytes(
    kind: crate::vulkan::BlockKind,
    (_, rows, cols): (usize, usize, usize),
) -> Result<usize> {
    let ty = block_type(kind);
    if !cols.is_multiple_of(ty.block_values()) {
        crate::bail!("{kind:?} rows of {cols} are not whole blocks");
    }
    Ok(ty.matrix_bytes(rows, cols))
}

// as `block_weight`, in host memory the device reads over the bus
pub(crate) fn host_block_weight(
    device: &crate::Device,
    kind: crate::vulkan::BlockKind,
    dims: (usize, usize, usize),
    bytes: &[u8],
) -> Result<Arc<Buffer>> {
    let uploaded = uploaded_blocks(kind, dims, bytes)?;
    let device = device.as_vulkan_device()?;
    let mut buffer = Buffer::exact_host(device.context.device(), uploaded.len()).map_err(vk_err)?;
    buffer.write(0, &uploaded).map_err(vk_err)?;
    Ok(Arc::new(buffer))
}

pub(crate) fn copy_block_expert(
    dst: &Buffer,
    src: &Buffer,
    kind: crate::vulkan::BlockKind,
    (dims, slot): ((usize, usize, usize), usize),
    (src_dims, expert): ((usize, usize, usize), usize),
) -> Result<()> {
    let size = expert_block_bytes(kind, dims)?;
    if (dims.1, dims.2) != (src_dims.1, src_dims.2) || slot >= dims.0 || expert >= src_dims.0 {
        crate::bail!("expert {expert} of {src_dims:?} does not copy into slot {slot} of {dims:?}");
    }
    dst.copy_from(slot * size, src, expert * size, size)
        .map(|_| ())
        .map_err(vk_err)
}

// experts `(slot, expert)` of `src` into `dst`, adjacent ones in one range, all between one pair of barriers
pub(crate) fn copy_block_experts(
    dst: &Buffer,
    src: &Buffer,
    kind: crate::vulkan::BlockKind,
    dims: ((usize, usize, usize), (usize, usize, usize)),
    pairs: &[(usize, usize)],
) -> Result<()> {
    let (dims, src_dims) = dims;
    let size = expert_block_bytes(kind, dims)?;
    if (dims.1, dims.2) != (src_dims.1, src_dims.2)
        || pairs
            .iter()
            .any(|&(slot, expert)| slot >= dims.0 || expert >= src_dims.0)
    {
        crate::bail!("experts of {src_dims:?} do not copy into {dims:?}");
    }
    let mut ranges: Vec<(usize, usize, usize)> = Vec::new();
    for &(slot, expert) in pairs {
        match ranges.last_mut() {
            Some((at, from, len)) if *at + *len == slot * size && *from + *len == expert * size => {
                *len += size
            }
            _ => ranges.push((slot * size, expert * size, size)),
        }
    }
    dst.copy_ranges_from(src, &ranges)
        .map(|_| ())
        .map_err(vk_err)
}

pub(crate) fn write_u32(t: &Tensor, at: usize, values: &[u32]) -> Result<()> {
    let (buffer, offset) = bound(t, DType::U32)?;
    if at + values.len() > t.elem_count() {
        crate::bail!("{} words at {at} of {}", values.len(), t.elem_count());
    }
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    buffer
        .write_ordered((offset + at) * 4, &bytes)
        .map_err(vk_err)
}

pub(crate) fn offload_route(
    ids: &Tensor,
    tables: &crate::vulkan::OffloadTables<'_>,
) -> Result<(Tensor, Tensor)> {
    let ids_b = bound(ids, DType::U32)?;
    let at_start = |t: &Tensor| -> Result<Arc<Buffer>> {
        let (buffer, offset) = bound(t, DType::U32)?;
        if offset != 0 {
            crate::bail!("an offloaded layer's tables start their buffers");
        }
        Ok(buffer)
    };
    let routes = ids.elem_count();
    let victims = tables.victims.elem_count();
    if tables.admitted.elem_count() < 2 * victims {
        crate::bail!("{victims} victims' admissions take {} words", 2 * victims);
    }
    let device = ids.device().as_vulkan_device()?.clone();
    let storage = || -> Result<VulkanStorage> {
        Ok(VulkanStorage {
            buffer: Arc::new(device.buffer(routes * 4)?),
            device: device.clone(),
            count: routes,
            dtype: DType::U32,
        })
    };
    let (routed, dst) = (storage()?, storage()?);
    let table = at_start(tables.table)?;
    let cache_table = at_start(tables.cache_table)?;
    let host_table = at_start(tables.host_table)?;
    let owners = at_start(tables.owners)?;
    let victim_slots = at_start(tables.victims)?;
    let admitted = at_start(tables.admitted)?;
    device
        .context
        .record(|r| {
            r.moe_offload_route(&inference_vulkan::OffloadRoute {
                routes,
                ids: (&ids_b.0, ids_b.1),
                host_base: tables.host_base,
                victims,
                table: &table,
                cache_table: &cache_table,
                host_table: &host_table,
                owners: &owners,
                victim_slots: &victim_slots,
                routed: &routed.buffer,
                dst: &dst.buffer,
                admitted: &admitted,
            })
        })
        .map_err(vk_err)?;
    Ok((tensor_of(routed, routes), tensor_of(dst, routes)))
}

pub(crate) fn copy_to_host(t: &Tensor) -> Result<crate::vulkan::HostCopy> {
    let (src, offset) = bound(t, DType::U32)?;
    let len = t.elem_count() * 4;
    let device = t.device().as_vulkan_device()?;
    let host = Arc::new(Buffer::host(device.context.device(), len).map_err(vk_err)?);
    let batch = host.copy_from(0, &src, offset * 4, len).map_err(vk_err)?;
    Ok(crate::vulkan::HostCopy {
        buffer: host,
        context: device.context.clone(),
        batch,
        words: t.elem_count(),
    })
}

pub(crate) fn zeroed_block_weight(
    device: &crate::Device,
    kind: crate::vulkan::BlockKind,
    dims: (usize, usize, usize),
) -> Result<Arc<Buffer>> {
    let bytes = dims.0 * expert_block_bytes(kind, dims)?;
    let device = device.as_vulkan_device()?;
    let mut buffer = Buffer::exact(device.context.device(), bytes).map_err(vk_err)?;
    buffer.fill(0).map_err(vk_err)?;
    Ok(Arc::new(buffer))
}

pub(crate) fn uninit_block_weight(
    device: &crate::Device,
    kind: crate::vulkan::BlockKind,
    dims: (usize, usize, usize),
) -> Result<Arc<Buffer>> {
    let bytes = dims.0 * expert_block_bytes(kind, dims)?;
    let device = device.as_vulkan_device()?;
    Ok(Arc::new(
        Buffer::new(device.context.device(), bytes).map_err(vk_err)?,
    ))
}

// the rows of a `vocab x cols` weight of `ty` blocks at the u32 `ids`
pub(crate) fn block_embedding(
    weights: &Arc<Buffer>,
    ty: BlockType,
    (vocab, cols): (usize, usize),
    ids: &Tensor,
) -> Result<Tensor> {
    let ids = ids.to_dtype(DType::U32)?.contiguous()?;
    let count = ids.elem_count();
    let (storage, layout) = ids.storage_and_layout();
    let crate::Storage::Vulkan(ids_storage) = &*storage else {
        crate::bail!("Vulkan block rows at ids on {:?}", ids.device());
    };
    let device = ids_storage.device.clone();
    let out = quantized_embedding(
        (ids_storage.buffer(), layout.start_offset()),
        count,
        weights,
        ty,
        vocab,
        cols,
        &device,
    )?;
    drop(storage);
    Ok(tensor_of(out, (count, cols)))
}

// `x (.., cols)` times a `rows x cols` weight of `ty` blocks, transposed
pub(crate) fn block_matmul(
    weights: &Arc<Buffer>,
    ty: BlockType,
    (rows, cols): (usize, usize),
    x: &Tensor,
) -> Result<Tensor> {
    // 16-bit float rows stay as they are, the matvec reading and writing them
    let x = match x.dtype() {
        DType::BF16 | DType::F16 => x.contiguous()?,
        _ => x.to_dtype(DType::F32)?.contiguous()?,
    };
    let mut dims = x.dims().to_vec();
    if dims.last() != Some(&cols) {
        crate::bail!("a ({rows}, {cols}) block weight times {:?}", x.shape());
    }
    let (storage, layout) = x.storage_and_layout();
    let crate::Storage::Vulkan(xs) = &*storage else {
        crate::bail!("a Vulkan block weight times a tensor on {:?}", x.device());
    };
    let out = quantized_mat_vec(xs, layout, weights, ty, rows, cols)?;
    drop(storage);
    *dims.last_mut().expect("dims hold cols") = rows;
    Ok(tensor_of(out, dims))
}

/// `y[slot] = W[ids[slot]] x[slot / x_div]` over a Q5_0 expert stack `(experts, rows, cols)` copied to `weights`, `ids`
/// `(tokens, k)`.
/// The routes an expert matvec runs: u32 `(tokens, k)` ids, the slots an activation row serves, and whether an id may
/// be [`crate::vulkan::SKIP_ROUTE`].
pub(crate) struct ExpertRoutes<'a> {
    pub ids: &'a Tensor,
    pub x_div: usize,
    pub skips: bool,
    /// with `skips`, an f32 `(slots, rows)` output already holding the skipped routes' rows (another stack's), which
    /// this one's routes are written into
    pub into: Option<&'a Tensor>,
    /// a second stack that ids at or past `base` read, and each route's cached slot to copy its expert into (or none)
    pub host: Option<SplitHost<'a>>,
}

pub(crate) struct SplitHost<'a> {
    pub buffer: &'a Arc<Buffer>,
    pub experts: usize,
    pub base: usize,
    pub dst: Option<&'a Tensor>,
}

pub(crate) fn expert_mat_vec(
    weights: &Arc<Buffer>,
    ty: BlockType,
    (experts, rows, cols): (usize, usize, usize),
    x: &Tensor,
    routes: ExpertRoutes<'_>,
) -> Result<Tensor> {
    let ExpertRoutes {
        ids,
        x_div,
        skips,
        into,
        host,
    } = routes;
    // f32, bf16 or f16 activations; the routes' rows come out f32
    let x_half = half_of(x.dtype());
    let x_dtype = if x_half.is_some() {
        x.dtype()
    } else {
        DType::F32
    };
    let (xb, ib) = (bound(x, x_dtype)?, bound(ids, DType::U32)?);
    let slots = ids.elem_count();
    let device = x.device().as_vulkan_device()?.clone();
    let scratch = Arc::new(device.buffer(inference_vulkan::MoeMatVec::scratch_bytes(
        &device.context,
        slots,
        x_div,
        cols,
    ))?);
    let routing =
        Arc::new(device.buffer(inference_vulkan::MoeMatVec::routing_bytes(slots, experts))?);
    let out = match into {
        Some(into) => {
            let (buffer, offset) = bound(into, DType::F32)?;
            if offset != 0 || into.elem_count() != slots * rows {
                crate::bail!(
                    "an expert matvec's output to keep is {slots} x {rows} f32 from its buffer's start"
                );
            }
            buffer
        }
        None => Arc::new(device.buffer(slots * rows * 4)?),
    };
    let weights: Arc<dyn Bound> = weights.clone();
    let dst = match host.as_ref().map(|h| h.dst) {
        Some(Some(dst)) => {
            let (buffer, offset) = bound(dst, DType::U32)?;
            if offset != 0 || dst.elem_count() != slots {
                crate::bail!(
                    "a split matvec's copy slots are {slots} u32 from their buffer's start"
                );
            }
            Some(buffer)
        }
        Some(None) => {
            let mut none = device.buffer(slots * 4)?;
            none.fill(inference_vulkan::MOE_SKIP_ROUTE)
                .map_err(vk_err)?;
            Some(Arc::new(none))
        }
        None => None,
    };
    let host = host.map(|h| (h.buffer.clone() as Arc<dyn Bound>, h.experts, h.base));
    device
        .context
        .record(|r| {
            r.moe_mat_vec(&inference_vulkan::MoeMatVec {
                host: host
                    .as_ref()
                    .zip(dst.as_ref())
                    .map(
                        |((weights, experts, base), dst)| inference_vulkan::MoeHostStack {
                            weights,
                            experts: *experts,
                            base: *base,
                            dst,
                        },
                    ),
                ty,
                weights: &weights,
                experts,
                rows,
                cols,
                slots,
                x_div,
                x: (&xb.0, xb.1),
                ids: (&ib.0, ib.1),
                y: &out,
                scratch: &scratch,
                routing: &routing,
                skips,
                keep: into.is_some(),
                x_half,
            })
        })
        .map_err(vk_err)?;
    if let Some(into) = into {
        return Ok(into.clone());
    }
    let out = VulkanStorage {
        buffer: out,
        device: device.clone(),
        count: slots * rows,
        dtype: DType::F32,
    };
    Ok(tensor_of(out, (slots, rows)))
}

// the geometry of vLLM-layout f32 or f16 caches (keys `[blocks, kv_heads, head_size / x, block_size, x]`), or of
// quantized HND rows `[blocks, kv_heads, block_size, row bytes]` holding `head_size` values each
// 16-bit units of a paged cache read row-major as (pages, heads, a, block_size, b): `(heads, a, block_size, b)`
fn cache_cells(cache: &Tensor) -> Result<(usize, usize, usize, usize)> {
    let units = cache.dtype().size_in_bytes();
    match (cache.dtype(), cache.dims()) {
        (DType::U8, &[_, heads, block_size, row]) if row.is_multiple_of(2) => {
            Ok((heads, 1, block_size, row / 2))
        }
        // NVFP4 rows, already 16-bit units
        (DType::I16, &[_, heads, block_size, row]) => Ok((heads, 1, block_size, row)),
        (DType::F16 | DType::F32, &[_, heads, a, block_size, x]) => {
            Ok((heads, a, block_size, x * units / 2))
        }
        (DType::F16 | DType::F32, &[_, heads, head_size, block_size]) => {
            Ok((heads, head_size, block_size, units / 2))
        }
        (dtype, dims) => crate::bail!("a QSA gather does not read a {dtype:?} cache of {dims:?}"),
    }
}

pub(crate) fn mat_vec_exact(
    weights: &Arc<Buffer>,
    (rows, cols): (usize, usize),
    x: &Tensor,
) -> Result<Option<Tensor>> {
    Ok(mat_vec_exact_with(weights, (rows, cols), None, None, x)?.map(|(y, _)| y))
}

/// Two Q8_0 weights of `cols` columns over the same `x`, in one dispatch: `(x W1^T, x W2^T)`, the second as
/// `2 sigmoid(scale x W2^T)` where `inject_scale` is given.
pub(crate) fn mat_vec_exact_pair(
    first: (&Arc<Buffer>, usize),
    second: (&Arc<Buffer>, usize),
    cols: usize,
    inject_scale: Option<f32>,
    x: &Tensor,
) -> Result<Option<(Tensor, Tensor)>> {
    Ok(
        mat_vec_exact_with(first.0, (first.1, cols), Some(second), inject_scale, x)?
            .and_then(|(y, y2)| y2.map(|y2| (y, y2))),
    )
}

fn mat_vec_exact_with(
    weights: &Arc<Buffer>,
    (rows, cols): (usize, usize),
    second: Option<(&Arc<Buffer>, usize)>,
    inject_scale: Option<f32>,
    x: &Tensor,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    let dims = x.dims().to_vec();
    if dims.last() != Some(&cols) {
        return Ok(None);
    }
    let x_rows = x.elem_count() / cols;
    if x_rows == 0 || x_rows > inference_vulkan::MatVecExact::MAX_ROWS {
        return Ok(None);
    }
    // bf16 activations and outputs stay bf16; anything else runs as f32
    let dtype = match x.dtype() {
        DType::BF16 => DType::BF16,
        _ => DType::F32,
    };
    let xb = bound(&x.to_dtype(dtype)?.contiguous()?, dtype)?;
    // the kernel reads the activations four at a time
    if !xb.1.is_multiple_of(4) {
        return Ok(None);
    }
    let device = x.device().as_vulkan_device()?.clone();
    let output = |rows: usize| -> Result<VulkanStorage> {
        Ok(VulkanStorage {
            buffer: Arc::new(device.buffer(x_rows * rows * dtype.size_in_bytes())?),
            device: device.clone(),
            count: x_rows * rows,
            dtype,
        })
    };
    let out = output(rows)?;
    let out2 = second.map(|(_, rows2)| output(rows2)).transpose()?;
    device
        .context
        .record(|r| {
            r.mat_vec_exact(&inference_vulkan::MatVecExact {
                rows,
                cols,
                x_rows,
                weights: (weights, 0),
                x: (&xb.0, xb.1 / 4),
                y: &out.buffer,
                second: second.zip(out2.as_ref()).map(|((w2, rows2), out2)| {
                    inference_vulkan::ExactSecond {
                        rows: rows2,
                        weights: (w2, 0),
                        y: &out2.buffer,
                        inject_scale,
                    }
                }),
                bf16: dtype == DType::BF16,
            })
        })
        .map_err(vk_err)?;
    let shaped = |storage: VulkanStorage, rows: usize| {
        let mut dims = dims.clone();
        *dims.last_mut().expect("checked above") = rows;
        tensor_of(storage, dims)
    };
    let y2 = second
        .zip(out2)
        .map(|((_, rows2), out2)| shaped(out2, rows2));
    Ok(Some((shaped(out, rows), y2)))
}

pub(crate) fn moe_combine(ys: &Tensor, weights: &Tensor, dtype: DType) -> Result<Tensor> {
    let (rows, k) = weights.dims2()?;
    let (slots, hidden) = ys.dims2()?;
    if slots != rows * k || !matches!(dtype, DType::F32 | DType::BF16 | DType::F16) {
        crate::bail!("a {dtype:?} combine of {slots} routes by ({rows}, {k}) weights");
    }
    let ys_dtype = if half_of(ys.dtype()).is_some() {
        ys.dtype()
    } else {
        DType::F32
    };
    let (yb, wb) = (bound(ys, ys_dtype)?, bound(weights, DType::F32)?);
    let device = ys.device().as_vulkan_device()?.clone();
    let count = rows * hidden;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * dtype.size_in_bytes())?),
        device: device.clone(),
        count,
        dtype,
    };
    device
        .context
        .record(|r| {
            r.moe_combine(&inference_vulkan::MoeCombine {
                rows,
                k,
                hidden,
                ys: (&yb.0, yb.1),
                weights: (&wb.0, wb.1),
                y: &out.buffer,
                ys_half: half_of(ys_dtype),
                y_half: half_of(dtype),
            })
        })
        .map_err(vk_err)?;
    Ok(tensor_of(out, (rows, hidden)))
}

pub(crate) fn hyper(
    op: crate::vulkan::HyperOp,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
) -> Result<Tensor> {
    use crate::vulkan::HyperOp as H;
    // every operand a's dtype, f32 or bf16
    let dtype = a.dtype();
    let (ab, bb, cb) = (
        bound(&a.contiguous()?, dtype)?,
        bound(&b.contiguous()?, dtype)?,
        bound(&c.contiguous()?, dtype)?,
    );
    let mut dims = a.dims().to_vec();
    let last = *dims
        .last()
        .ok_or_else(|| crate::Error::msg("a hyper op takes rows"))?;
    let rows = a.elem_count() / last.max(1);
    let (count, rows_arg) = match op {
        H::GroupNorm { .. } => (a.elem_count(), rows),
        H::Mix { streams, hidden } => {
            *dims.last_mut().expect("checked above") = hidden;
            if last != streams * hidden {
                crate::bail!("a hyper mix of {streams} x {hidden} over rows of {last}");
            }
            (rows * hidden, rows)
        }
        H::ScaledSilu { .. } | H::InjectWeights { .. } => (a.elem_count(), a.elem_count()),
        H::InjectAdd { streams, hidden } => {
            if last != streams * hidden {
                crate::bail!("a hyper write-back of {streams} x {hidden} over rows of {last}");
            }
            (a.elem_count(), rows)
        }
        H::GatedAdd { hidden } => {
            if last != hidden || c.elem_count() != rows || b.elem_count() != a.elem_count() {
                crate::bail!("a gated add over rows of {last}, not {hidden}");
            }
            (a.elem_count(), rows)
        }
    };
    let device = a.device().as_vulkan_device()?.clone();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * dtype.size_in_bytes())?),
        device: device.clone(),
        count,
        dtype,
    };
    device
        .context
        .record(|r| {
            r.hyper(&inference_vulkan::Hyper {
                op: match op {
                    H::GroupNorm { group, width, eps } => {
                        inference_vulkan::HyperOp::GroupNorm { group, width, eps }
                    }
                    H::Mix { streams, hidden } => {
                        inference_vulkan::HyperOp::Mix { streams, hidden }
                    }
                    H::ScaledSilu { scale } => inference_vulkan::HyperOp::ScaledSilu { scale },
                    H::InjectWeights { scale } => {
                        inference_vulkan::HyperOp::InjectWeights { scale }
                    }
                    H::InjectAdd { streams, hidden } => {
                        inference_vulkan::HyperOp::InjectAdd { streams, hidden }
                    }
                    H::GatedAdd { hidden } => inference_vulkan::HyperOp::GatedAdd { hidden },
                },
                rows: rows_arg,
                a: (&ab.0, ab.1),
                b: (&bb.0, bb.1),
                c: (&cb.0, cb.1),
                out: &out.buffer,
                bf16: dtype == DType::BF16,
            })
        })
        .map_err(vk_err)?;
    Ok(tensor_of(out, dims))
}

pub(crate) fn hyper_inject_norm(
    streams: &Tensor,
    output: &Tensor,
    inject: &Tensor,
    scale: &Tensor,
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    // every operand the streams' dtype, f32 or bf16
    let dtype = streams.dtype();
    let dims = streams.dims().to_vec();
    let width = *dims
        .last()
        .ok_or_else(|| crate::Error::msg("a hyper write-back takes rows"))?;
    let hidden = output.dim(crate::D::Minus1)?;
    let n_streams = inject.dim(crate::D::Minus1)?;
    if hidden > inference_vulkan::HYPER_INJECT_NORM_MAX_HIDDEN
        || width != n_streams * hidden
        || scale.elem_count() != width
    {
        return Ok(None);
    }
    let rows = streams.elem_count() / width.max(1);
    let (sb, ob, ib, cb) = (
        bound(&streams.contiguous()?, dtype)?,
        bound(&output.contiguous()?, dtype)?,
        bound(&inject.contiguous()?, dtype)?,
        bound(&scale.contiguous()?, dtype)?,
    );
    let device = streams.device().as_vulkan_device()?.clone();
    let count = streams.elem_count();
    let storage = || -> Result<VulkanStorage> {
        Ok(VulkanStorage {
            buffer: Arc::new(device.buffer(count.max(1) * dtype.size_in_bytes())?),
            device: device.clone(),
            count,
            dtype,
        })
    };
    let (streams_out, normed) = (storage()?, storage()?);
    device
        .context
        .record(|r| {
            r.hyper_inject_norm(&inference_vulkan::HyperInjectNorm {
                rows,
                streams: n_streams,
                hidden,
                eps,
                streams_in: (&sb.0, sb.1),
                output: (&ob.0, ob.1),
                inject: (&ib.0, ib.1),
                scale: (&cb.0, cb.1),
                streams_out: &streams_out.buffer,
                normed: &normed.buffer,
                bf16: dtype == DType::BF16,
            })
        })
        .map_err(vk_err)?;
    Ok(Some((
        tensor_of(streams_out, dims.clone()),
        tensor_of(normed, dims),
    )))
}

pub(crate) fn qsa_keep_bits(cells: &Tensor, n_kv: usize) -> Result<Tensor> {
    let (rows, width) = cells.dims2()?;
    let words = n_kv.div_ceil(32);
    let cb = bound(&cells.contiguous()?, DType::U32)?;
    let device = cells.device().as_vulkan_device()?.clone();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer((rows * words).max(1) * 4)?),
        device: device.clone(),
        count: rows * words,
        dtype: DType::U32,
    };
    device
        .context
        .record(|r| {
            r.qsa_keep_bits(&inference_vulkan::QsaKeepBits {
                rows,
                width,
                words,
                cells: (&cb.0, cb.1),
                bits: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    Ok(tensor_of(out, (rows, words)))
}

pub(crate) fn qsa_scores(
    q: &Tensor,
    (keys, keys_hi): (&Tensor, &Tensor),
    cells: &Tensor,
    rows_per_seq: usize,
    scale: f32,
) -> Result<Option<Tensor>> {
    let (rows, heads, d) = q.dims3()?;
    let (_, split) = keys.dims2()?;
    let (seqs, pools) = cells.dims2()?;
    let half = keys.dtype();
    let fits = matches!(half, DType::F16 | DType::BF16)
        && keys_hi.dtype() == half
        && keys_hi.dim(1)? == d - split
        && keys.is_contiguous()
        && keys_hi.is_contiguous()
        && heads <= inference_vulkan::QsaScores::MAX_HEADS
        && d <= inference_vulkan::QsaScores::MAX_D
        && [
            d,
            split,
            keys.layout().start_offset(),
            keys_hi.layout().start_offset(),
        ]
        .iter()
        .all(|v| v % 4 == 0)
        && rows == seqs * rows_per_seq;
    if !fits {
        return Ok(None);
    }
    let (qb, kb, hb, cb) = (
        bound(&q.to_dtype(DType::F32)?.contiguous()?, DType::F32)?,
        bound(keys, half)?,
        bound(keys_hi, half)?,
        bound(&cells.contiguous()?, DType::U32)?,
    );
    let device = q.device().as_vulkan_device()?.clone();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(rows * pools * 4)?),
        device: device.clone(),
        count: rows * pools,
        dtype: DType::F32,
    };
    device
        .context
        .record(|r| {
            r.qsa_scores(&inference_vulkan::QsaScores {
                rows,
                rows_per_seq,
                heads,
                d,
                split,
                pools,
                scale,
                f16: half == DType::F16,
                q: (&qb.0, qb.1),
                keys: (&kb.0, kb.1),
                keys_hi: (&hb.0, hb.1),
                cells: (&cb.0, cb.1),
                scores: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, (rows, pools))))
}

pub(crate) fn qsa_select_cells(
    scores: &Tensor,
    positions: &Tensor,
    (k, ratio, width): (usize, usize, usize),
) -> Result<Tensor> {
    let (rows, n_pool) = scores.dims2()?;
    let (sb, pb) = (
        bound(&scores.contiguous()?, DType::F32)?,
        bound(&positions.contiguous()?, DType::U32)?,
    );
    let device = scores.device().as_vulkan_device()?.clone();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(rows * width * 4)?),
        device: device.clone(),
        count: rows * width,
        dtype: DType::U32,
    };
    // past one segment, each segment's top k first, so a few rows' selection is not a few workgroups' walk
    let segments = if rows < QSA_SELECT_SPLIT_ROWS {
        n_pool.div_ceil(QSA_SELECT_SEGMENT)
    } else {
        1
    };
    let scratch = if segments > 1 {
        let n = rows * segments * k * 4;
        Some((Arc::new(device.buffer(n)?), Arc::new(device.buffer(n)?)))
    } else {
        None
    };
    device
        .context
        .record(|r| {
            r.qsa_select_cells(&inference_vulkan::QsaSelectCells {
                segments: scratch.as_ref().map(|(candidates, blocks)| {
                    inference_vulkan::QsaSelectSegments {
                        count: segments,
                        candidates,
                        blocks,
                    }
                }),
                rows,
                n_pool,
                width,
                k,
                ratio,
                scores: (&sb.0, sb.1),
                positions: (&pb.0, pb.1),
                cells: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    Ok(tensor_of(out, (rows, width)))
}

/// `max(t, bound)` (or `min` without `max`) elementwise on the device, the bound pushed with the kernel rather than
/// uploaded as a tensor; `None` where the map kernel does not take `t`.
pub(crate) fn scalar_bound(t: &Tensor, bound: f64, max: bool) -> Result<Option<Tensor>> {
    let storage = match &*t.storage() {
        crate::Storage::Vulkan(s) if s.native(t.layout()) => {
            let op = if max {
                MapOp::MaxScalar
            } else {
                MapOp::MinScalar
            };
            s.map_f32(op, t.layout(), None, [bound as f32, 0.0])?
        }
        _ => return Ok(None),
    };
    Ok(Some(crate::tensor::from_storage(
        crate::Storage::Vulkan(storage),
        t.shape().clone(),
        crate::op::BackpropOp::none(),
        false,
    )))
}

/// An unset `count`-element storage in host RAM the device reads and writes over the bus (a host K/V).
pub(crate) fn empty_host(
    device: &VulkanDevice,
    count: usize,
    dtype: DType,
) -> Result<VulkanStorage> {
    let buffer = Buffer::exact_host(device.context.device(), count * dtype.size_in_bytes())
        .map_err(vk_err)?;
    Ok(VulkanStorage {
        buffer: Arc::new(buffer),
        device: device.clone(),
        count,
        dtype,
    })
}

/// Whether `t` lives in host RAM a discrete device reads over the bus.
pub(crate) fn in_host_memory(t: &Tensor) -> bool {
    match &*t.storage_and_layout().0 {
        crate::Storage::Vulkan(storage) => storage.buffer.in_host_memory(),
        _ => false,
    }
}

/// The dim-0 `pages` (u32) of contiguous `cache`, any dtype, copied whole into a fresh device storage in their order.
pub(crate) fn gather_pages(cache: &Tensor, pages: &Tensor) -> Result<Tensor> {
    let n = pages.elem_count();
    let dims = cache.dims();
    let page_bytes = dims[1..].iter().product::<usize>() * cache.dtype().size_in_bytes();
    let offset_bytes = cache.layout().start_offset() * cache.dtype().size_in_bytes();
    if !cache.is_contiguous() || !page_bytes.is_multiple_of(4) || !offset_bytes.is_multiple_of(4) {
        crate::bail!(
            "gather_pages takes a contiguous cache of whole-word pages, not {:?} {:?}",
            cache.dtype(),
            cache.shape()
        );
    }
    let (cb, _) = bound(cache, cache.dtype())?;
    let ids = pages.flatten_all()?.contiguous()?;
    let (ib, ioff) = bound(&ids, DType::U32)?;
    let device = cache.device().as_vulkan_device()?.clone();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(n * page_bytes)?),
        device: device.clone(),
        count: n * page_bytes / cache.dtype().size_in_bytes(),
        dtype: cache.dtype(),
    };
    device
        .context
        .record(|r| {
            r.select_b32(&Select {
                left: 1,
                src_dim: dims[0],
                right: page_bytes / 4,
                n,
                gather: false,
                src: (&cb, offset_bytes / 4),
                ids: (&ib, ioff),
                out: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    let mut shape = dims.to_vec();
    shape[0] = n;
    Ok(Tensor::from((
        crate::Storage::Vulkan(out),
        crate::Shape::from(shape),
    )))
}

pub(crate) fn copy_rows(src: &Tensor, dst: &Tensor, indices: &Tensor) -> Result<()> {
    let rows = indices.dims1()?;
    let row_elems = dst.dims()[1..].iter().product::<usize>();
    let size = dst.dtype().size_in_bytes();
    // a row of an odd count of 16-bit values (a bf16 state of one value a slot) moves in halves
    let unit = if size == 2
        && !((row_elems * size).is_multiple_of(4)
            && (dst.layout().start_offset() * size).is_multiple_of(4)
            && (src.layout().start_offset() * size).is_multiple_of(4))
    {
        2
    } else {
        4
    };
    if src.dtype() != dst.dtype()
        || src.elem_count() != rows * row_elems
        || !(row_elems * size).is_multiple_of(unit)
        || !(dst.layout().start_offset() * size).is_multiple_of(unit)
    {
        crate::bail!(
            "copy_rows takes {rows} rows of a {:?} {:?} into {:?} {:?} in whole units",
            src.dtype(),
            src.shape(),
            dst.dtype(),
            dst.shape()
        );
    }
    let src = src.contiguous()?;
    if !(src.layout().start_offset() * size).is_multiple_of(unit) {
        crate::bail!("copy_rows' source starts mid-unit");
    }
    let (sb, db, ib) = (
        bound(&src, src.dtype())?,
        bound(dst, dst.dtype())?,
        bound(&indices.contiguous()?, DType::U32)?,
    );
    let words = |at: usize| at * size / unit;
    let device = dst.device().as_vulkan_device()?.clone();
    device
        .context
        .record(|r| {
            r.copy_rows(&inference_vulkan::CopyRows {
                rows,
                row_words: row_elems * size / unit,
                halves: unit == 2,
                src: (&sb.0, words(sb.1)),
                dst: (&db.0, words(db.1)),
                indices: (&ib.0, ib.1),
            })
        })
        .map_err(vk_err)
}

pub(crate) fn qsa_decode_plan(
    table: &Tensor,
    context_lens: &Tensor,
    (block_size, ratio, k, pools): (usize, usize, usize, usize),
) -> Result<Tensor> {
    let (rows, table_width) = table.dims2()?;
    let (tb, lb) = (
        bound(&table.contiguous()?, DType::U32)?,
        bound(&context_lens.contiguous()?, DType::U32)?,
    );
    let width = ratio + 2 + pools;
    let device = table.device().as_vulkan_device()?.clone();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(rows * width * 4)?),
        device: device.clone(),
        count: rows * width,
        dtype: DType::U32,
    };
    device
        .context
        .record(|r| {
            r.qsa_decode_plan(&inference_vulkan::QsaDecodePlan {
                rows,
                table_width,
                block_size,
                ratio,
                k,
                pools,
                table: (&tb.0, tb.1),
                context_lens: (&lb.0, lb.1),
                plan: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    Ok(tensor_of(out, (rows, width)))
}

pub(crate) fn qsa_gather_cells(
    cache: &Tensor,
    table: &Tensor,
    cells: &Tensor,
    blocks_per_row: usize,
) -> Result<Tensor> {
    let (heads, a, block_size, b) = cache_cells(cache)?;
    let (rows, table_width) = table.dims2()?;
    let (cell_rows, width) = cells.dims2()?;
    if cell_rows != rows {
        crate::bail!("a QSA gather takes a table row a cell row, got {rows} and {cell_rows}");
    }
    let (cache_b, cache_at) = bound(cache, cache.dtype())?;
    let units = cache.dtype().size_in_bytes();
    if !(cache_at * units).is_multiple_of(2) {
        crate::bail!("a QSA gather reads its cache from an even byte");
    }
    let (tb, cb) = (
        bound(&table.contiguous()?, DType::U32)?,
        bound(&cells.contiguous()?, DType::U32)?,
    );
    let device = cache.device().as_vulkan_device()?.clone();
    let halves = rows * blocks_per_row * heads * a * block_size * b;
    let count = halves * 2 / units;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(halves * 2)?),
        device: device.clone(),
        count,
        dtype: cache.dtype(),
    };
    device
        .context
        .record(|r| {
            r.qsa_gather(&inference_vulkan::QsaGather {
                heads,
                a,
                block_size,
                b,
                rows,
                blocks_per_row,
                width,
                table_width,
                cache: (&cache_b, cache_at * units / 2),
                table: (&tb.0, tb.1),
                cells: (&cb.0, cb.1),
                out: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    let mut dims = cache.dims().to_vec();
    dims[0] = rows * blocks_per_row;
    Ok(tensor_of(out, dims))
}

// a kept-block cache slot's cells, and the ways of its sets (qsa_cache.comp)
const QSA_CACHE_CELLS: usize = 4;
const QSA_CACHE_WAYS: usize = 16;

pub(crate) fn qsa_block_slots(
    key_cache: &Tensor,
    value_cache: &Tensor,
    slots: usize,
) -> Result<crate::vulkan::QsaBlockSlots> {
    if !slots.is_multiple_of(QSA_CACHE_WAYS) || !(slots / QSA_CACHE_WAYS).is_power_of_two() {
        crate::bail!(
            "a kept-block cache takes a power of two sets of {QSA_CACHE_WAYS} slots, not {slots} slots"
        );
    }
    let device = key_cache.device();
    let slot_rows = |cache: &Tensor| -> Result<Tensor> {
        let (heads, a, _, b) = cache_cells(cache)?;
        Tensor::zeros(slots * heads * a * QSA_CACHE_CELLS * b, DType::F16, device)
    };
    Ok(crate::vulkan::QsaBlockSlots {
        k: slot_rows(key_cache)?,
        v: slot_rows(value_cache)?,
        owner: Tensor::full(u32::MAX, slots, device)?,
        stamp: Tensor::zeros(slots, DType::U32, device)?,
        clock: Tensor::zeros(1, DType::U32, device)?,
        sets: slots / QSA_CACHE_WAYS,
    })
}

// a gather's cache cells `(heads, a, block_size, b)`, cache buffer and offset in 16-bit units, and its compact output
type GatherParts = (
    (usize, usize, usize, usize),
    Arc<Buffer>,
    usize,
    VulkanStorage,
);

fn buffer_of(t: &Tensor) -> Result<Arc<Buffer>> {
    match &*t.storage() {
        crate::Storage::Vulkan(s) => Ok(s.buffer.clone()),
        _ => crate::bail!("a Vulkan kernel's operand is on {:?}", t.device()),
    }
}

/// As [`qsa_gather_cells`] for a layer's K and V caches, through its kept-block cache: hits from device memory, misses
/// from the cache into the slots they take.
pub(crate) fn qsa_gather_cells_cached(
    (key_cache, value_cache): (&Tensor, &Tensor),
    table: &Tensor,
    cells: &Tensor,
    kept: &Tensor,
    blocks_per_row: usize,
    slots: &crate::vulkan::QsaBlockSlots,
) -> Result<(Tensor, Tensor)> {
    let (rows, table_width) = table.dims2()?;
    let (cell_rows, width) = cells.dims2()?;
    if cell_rows != rows || kept.elem_count() != rows {
        crate::bail!("a cached QSA gather takes a table row, a cell row and a kept count a row");
    }
    let (tb, cb, kb) = (
        bound(&table.contiguous()?, DType::U32)?,
        bound(&cells.contiguous()?, DType::U32)?,
        bound(&kept.flatten_all()?.contiguous()?, DType::U32)?,
    );
    let device = key_cache.device().as_vulkan_device()?.clone();
    let groups = rows * width.div_ceil(QSA_CACHE_CELLS);
    let scratch =
        |words: usize| -> Result<Arc<Buffer>> { Ok(Arc::new(device.buffer(words.max(1) * 4)?)) };
    let (slot_of, block_of) = (scratch(groups)?, scratch(groups)?);
    let (set_count, set_items) = (scratch(slots.sets)?, scratch(slots.sets * QSA_CACHE_WAYS)?);
    let (owner, stamp, clock) = (
        buffer_of(&slots.owner)?,
        buffer_of(&slots.stamp)?,
        buffer_of(&slots.clock)?,
    );
    let (_, _, block_size, _) = cache_cells(key_cache)?;
    let parts = |cache: &Tensor| -> Result<GatherParts> {
        let dims = cache_cells(cache)?;
        let (cache_b, cache_at) = bound(cache, cache.dtype())?;
        let units = cache.dtype().size_in_bytes();
        if !(cache_at * units).is_multiple_of(2) {
            crate::bail!("a QSA gather reads its cache from an even byte");
        }
        let halves = rows * blocks_per_row * dims.0 * dims.1 * dims.2 * dims.3;
        let out = VulkanStorage {
            buffer: Arc::new(device.buffer(halves * 2)?),
            device: device.clone(),
            count: halves * 2 / units,
            dtype: cache.dtype(),
        };
        Ok((dims, cache_b, cache_at * units / 2, out))
    };
    let (k_parts, v_parts) = (parts(key_cache)?, parts(value_cache)?);
    let (k_slots, v_slots) = (buffer_of(&slots.k)?, buffer_of(&slots.v)?);
    device
        .context
        .record(|r| {
            for phase in [
                inference_vulkan::QsaCachePhase::Advance,
                inference_vulkan::QsaCachePhase::Lookup,
                inference_vulkan::QsaCachePhase::Assign,
            ] {
                r.qsa_cache_plan(&inference_vulkan::QsaCachePlan {
                    phase,
                    rows,
                    width,
                    table_width,
                    block_size,
                    sets: slots.sets,
                    table: (&tb.0, tb.1),
                    cells: (&cb.0, cb.1),
                    kept: (&kb.0, kb.1),
                    owner: &owner,
                    stamp: &stamp,
                    clock: &clock,
                    slot_of: &slot_of,
                    block_of: &block_of,
                    set_count: &set_count,
                    set_items: &set_items,
                })?;
            }
            for ((dims, cache_b, cache_at, out), cached) in
                [(&k_parts, &k_slots), (&v_parts, &v_slots)]
            {
                r.qsa_gather_cached(&inference_vulkan::QsaGatherCached {
                    gather: inference_vulkan::QsaGather {
                        heads: dims.0,
                        a: dims.1,
                        block_size: dims.2,
                        b: dims.3,
                        rows,
                        blocks_per_row,
                        width,
                        table_width,
                        cache: (cache_b, *cache_at),
                        table: (&tb.0, tb.1),
                        cells: (&cb.0, cb.1),
                        out: &out.buffer,
                    },
                    slot_of: &slot_of,
                    cached,
                })?;
            }
            Ok(())
        })
        .map_err(vk_err)?;
    let compact = |cache: &Tensor, out: VulkanStorage| {
        let mut dims = cache.dims().to_vec();
        dims[0] = rows * blocks_per_row;
        tensor_of(out, dims)
    };
    Ok((
        compact(key_cache, k_parts.3),
        compact(value_cache, v_parts.3),
    ))
}

/// The cached blocks holding the cells written at i64 `slot_mapping` dropped from a kept-block cache.
pub(crate) fn qsa_cache_invalidate(
    slots: &crate::vulkan::QsaBlockSlots,
    slot_mapping: &Tensor,
) -> Result<()> {
    let mapping = slot_mapping.flatten_all()?.contiguous()?;
    let (mb, moff) = bound(&mapping, DType::I64)?;
    let owner = buffer_of(&slots.owner)?;
    let device = slots.owner.device().as_vulkan_device()?.clone();
    device
        .context
        .record(|r| {
            r.qsa_cache_invalidate(&inference_vulkan::QsaCacheInvalidate {
                n: mapping.elem_count(),
                sets: slots.sets,
                slots: (&mb, moff * 2),
                owner: &owner,
            })
        })
        .map_err(vk_err)
}

/// Every slot of a kept-block cache emptied.
pub(crate) fn qsa_cache_clear(slots: &crate::vulkan::QsaBlockSlots) -> Result<()> {
    let owner = buffer_of(&slots.owner)?;
    let (stamp, clock) = (buffer_of(&slots.stamp)?, buffer_of(&slots.clock)?);
    let device = slots.owner.device().as_vulkan_device()?.clone();
    device
        .context
        .record(|r| {
            r.qsa_cache_plan(&inference_vulkan::QsaCachePlan {
                phase: inference_vulkan::QsaCachePhase::Clear,
                rows: 0,
                width: 0,
                table_width: 0,
                block_size: 0,
                sets: slots.sets,
                table: (&owner, 0),
                cells: (&owner, 0),
                kept: (&owner, 0),
                owner: &owner,
                stamp: &stamp,
                clock: &clock,
                slot_of: &owner,
                block_of: &owner,
                set_count: &owner,
                set_items: &owner,
            })
        })
        .map_err(vk_err)
}

fn cache_shape(
    key_cache: &Tensor,
    value_cache: &Tensor,
    head_size: usize,
) -> Result<inference_vulkan::CacheShape> {
    if key_cache.dtype() == DType::I16 && value_cache.dtype() == DType::I16 {
        // NVFP4 rows (inference_paged_attn's NVFP4_CACHE_DTYPE): their bytes as 16-bit units
        let (_, kv_heads, block_size, k_row) = key_cache.dims4()?;
        let (_, _, _, v_row) = value_cache.dims4()?;
        let nvfp4 = |row: usize| inference_vulkan::CacheShape::nvfp4_row(row * 2, head_size);
        if !nvfp4(k_row) || !nvfp4(v_row) {
            crate::bail!(
                "Vulkan's NVFP4 cache rows of {k_row} / {v_row} 16-bit units do not hold head size {head_size}"
            );
        }
        let bits = inference_vulkan::NVFP4_BITS;
        return Ok(inference_vulkan::CacheShape {
            kv_heads,
            head_size,
            block_size,
            x: 0,
            f16: false,
            quant: Some((bits, bits)),
        });
    }
    if key_cache.dtype() == DType::U8 && value_cache.dtype() == DType::U8 {
        let (_, kv_heads, block_size, k_row) = key_cache.dims4()?;
        let (_, _, _, v_row) = value_cache.dims4()?;
        let bits = |row| inference_vulkan::CacheShape::quant_bits(row, head_size);
        let (Some(k), Some(v)) = (bits(k_row), bits(v_row)) else {
            crate::bail!(
                "Vulkan's quantized cache rows of {k_row} / {v_row} bytes do not hold head size {head_size}"
            );
        };
        return Ok(inference_vulkan::CacheShape {
            kv_heads,
            head_size,
            block_size,
            x: 0,
            f16: false,
            quant: Some((k, v)),
        });
    }
    let (_, kv_heads, _, block_size, x) = key_cache.dims5()?;
    let (_, _, cache_head, _) = value_cache.dims4()?;
    let f16 = match (key_cache.dtype(), value_cache.dtype()) {
        (DType::F32, DType::F32) => false,
        (DType::F16, DType::F16) => true,
        (k, v) => {
            crate::bail!("Vulkan's paged caches are f32, f16 or quantized, got {k:?} / {v:?}")
        }
    };
    if cache_head != head_size {
        crate::bail!("Vulkan's paged caches hold head size {cache_head}, not {head_size}");
    }
    Ok(inference_vulkan::CacheShape {
        kv_heads,
        head_size,
        block_size,
        x,
        f16,
        quant: None,
    })
}

// a quantized cache's query in its rotated space, f32 in a buffer of its own (from a 16-bit `q` where `q_half`)
fn rotated_query(
    device: &VulkanDevice,
    shape: &inference_vulkan::CacheShape,
    q: (Arc<inference_vulkan::Buffer>, usize),
    count: usize,
    q_half: Option<Half>,
) -> Result<(Arc<inference_vulkan::Buffer>, usize)> {
    if !shape.rotated() {
        return Ok(q);
    }
    let rotated = Arc::new(device.buffer(count * 4)?);
    let halves = q_half.map_or(
        inference_vulkan::HadamardHalves::None,
        inference_vulkan::HadamardHalves::From,
    );
    device
        .context
        .record(|r| r.hadamard_32((&q.0, q.1), (&rotated, 0), count, halves))
        .map_err(vk_err)?;
    Ok((rotated, 0))
}

pub(crate) fn paged_cache_write(
    key: &Tensor,
    value: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slot_mapping: &Tensor,
) -> Result<()> {
    // a float cache of head-major rows (QSA's indexer layers) rather than vLLM's layout
    if key_cache.rank() == 4 && !matches!(key_cache.dtype(), DType::U8 | DType::I16) {
        for (rows, cache) in [(key, key_cache), (value, value_cache)] {
            paged_rows_write(rows, cache, slot_mapping)?;
        }
        return Ok(());
    }
    let shape = cache_shape(key_cache, value_cache, key.dim(2)?)?;
    let tokens = key.dim(0)?;
    // 16-bit rows go into an f16 or quantized cache as they are
    let half = half_of(key.dtype())
        .filter(|_| value.dtype() == key.dtype() && (shape.f16 || shape.quant.is_some()));
    let rows = |t: &Tensor| match half {
        Some(_) => t.contiguous(),
        None => widened(t),
    };
    let dtype = if half.is_some() {
        key.dtype()
    } else {
        DType::F32
    };
    let (k, v) = (bound(&rows(key)?, dtype)?, bound(&rows(value)?, dtype)?);
    let (kc, vc) = (
        bound(key_cache, key_cache.dtype())?,
        bound(value_cache, value_cache.dtype())?,
    );
    let slots = slot_mapping
        .to_device(key.device())?
        .to_dtype(DType::I64)?
        .contiguous()?;
    let sb = match &*slots.storage() {
        crate::Storage::Vulkan(s) => (s.buffer.clone(), slots.layout().start_offset()),
        _ => crate::bail!("paged_cache_write: the slots are not on the Vulkan device"),
    };
    let device = key.device().as_vulkan_device()?.clone();
    device
        .context
        .record(|r| {
            r.paged_cache_write(&inference_vulkan::PagedWrite {
                shape,
                tokens,
                key: (&k.0, k.1),
                value: (&v.0, v.1),
                key_cache: &kc.0,
                value_cache: &vc.0,
                slots: (&sb.0, sb.1),
                half,
            })
        })
        .map_err(vk_err)
}

pub(crate) fn paged_gather_quant(
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_tables: &Tensor,
    starts: &Tensor,
    tokens: usize,
    head_size: usize,
) -> Result<(Tensor, Tensor)> {
    let shape = cache_shape(key_cache, value_cache, head_size)?;
    let (sequences, table_width) = block_tables.dims2()?;
    if starts.dims1()? != sequences + 1 {
        crate::bail!(
            "{sequences} sequences' rows gathered with starts {:?}",
            starts.shape()
        );
    }
    let on_device = |t: &Tensor| -> Result<Tensor> {
        t.to_device(key_cache.device())?
            .to_dtype(DType::U32)?
            .contiguous()
    };
    let (tables, starts) = (on_device(block_tables)?, on_device(starts)?);
    let (kc, vc) = (
        bound(key_cache, key_cache.dtype())?,
        bound(value_cache, value_cache.dtype())?,
    );
    let (tb, sb) = (bound(&tables, DType::U32)?, bound(&starts, DType::U32)?);
    let device = key_cache.device().as_vulkan_device()?.clone();
    let count = tokens * shape.kv_heads * head_size;
    let out = || -> Result<VulkanStorage> {
        Ok(VulkanStorage {
            buffer: Arc::new(device.buffer(count * 4)?),
            device: device.clone(),
            count,
            dtype: DType::F32,
        })
    };
    let (keys, values) = (out()?, out()?);
    device
        .context
        .record(|r| {
            r.kv_gather(&inference_vulkan::KvGather {
                shape,
                sequences,
                tokens,
                key_cache: &kc.0,
                value_cache: &vc.0,
                block_tables: (&tb.0, tb.1),
                table_width,
                starts: (&sb.0, sb.1),
                key_out: &keys.buffer,
                value_out: &values.buffer,
            })
        })
        .map_err(vk_err)?;
    let rows = (tokens, shape.kv_heads, head_size);
    Ok((tensor_of(keys, rows), tensor_of(values, rows)))
}

// `rows` `(tokens, heads, row)` into a head-major float cache `(pages, heads, block_size, row)` at the i64 slots
fn paged_rows_write(rows: &Tensor, cache: &Tensor, slot_mapping: &Tensor) -> Result<()> {
    let (_, heads, block_size, row) = cache.dims4()?;
    let (tokens, row_heads, row_len) = rows.dims3()?;
    if (row_heads, row_len) != (heads, row) {
        crate::bail!(
            "rows {:?} do not fit the cache {:?}",
            rows.shape(),
            cache.shape()
        );
    }
    let units = cache.dtype().size_in_bytes() / 2;
    // f32 rows into a 16-bit float cache round as the write reads them
    let from_f32 = match (rows.dtype(), cache.dtype()) {
        (DType::F32, DType::F16) => Some(inference_vulkan::Half::F16),
        (DType::F32, DType::BF16) => Some(inference_vulkan::Half::Bf16),
        _ => None,
    };
    let src = match from_f32 {
        Some(_) => rows.contiguous()?,
        None => rows.to_dtype(cache.dtype())?.contiguous()?,
    };
    let sb = bound(&src, src.dtype())?;
    let slots = slot_mapping
        .to_device(rows.device())?
        .to_dtype(DType::I64)?
        .contiguous()?;
    let lb = match &*slots.storage() {
        crate::Storage::Vulkan(s) => (s.buffer.clone(), slots.layout().start_offset()),
        _ => crate::bail!("paged_rows_write: the slots are not on the Vulkan device"),
    };
    let (cb, cache_at) = bound(cache, cache.dtype())?;
    if cache_at != 0 {
        crate::bail!("paged_rows_write: the cache starts its buffer");
    }
    let device = rows.device().as_vulkan_device()?.clone();
    device
        .context
        .record(|r| {
            r.paged_rows_write(&inference_vulkan::PagedRowsWrite {
                tokens,
                heads,
                block_size,
                row: row * units,
                src: (
                    &sb.0,
                    if from_f32.is_some() {
                        sb.1
                    } else {
                        sb.1 * units
                    },
                ),
                from_f32,
                slots: (&lb.0, lb.1),
                cache: &cb,
            })
        })
        .map_err(vk_err)
}

// the rows each kv head's keys span when a decode can read them in place: each head's rows a run, heads evenly apart
fn decode_key_stride(t: &Tensor) -> Option<usize> {
    let (batch, kv_heads, keys, head) = t.dims4().ok()?;
    let s = t.stride();
    if s[3] != 1 || s[2] != head {
        return None;
    }
    let rows = if kv_heads == 1 { keys } else { s[1] / head };
    let even = s[1].is_multiple_of(head) || kv_heads == 1;
    (even && rows >= keys && (batch == 1 || s[0] == kv_heads * rows * head)).then_some(rows)
}

pub(crate) fn flash_attn(op: &crate::vulkan::FlashAttn<'_>) -> Result<Option<Tensor>> {
    let f32 = DType::F32;
    let (batch, heads, positions, head_size) = op.q.dims4()?;
    let (k_batch, kv_heads, keys, k_head) = op.k.dims4()?;
    let shapes_match = k_batch == batch && k_head == head_size && op.v.dims() == op.k.dims();
    let dtype = op.q.dtype();
    let one_float_dtype = matches!(dtype, DType::F32 | DType::BF16 | DType::F16)
        && [op.k, op.v].iter().all(|t| t.dtype() == dtype);
    if !shapes_match
        || !one_float_dtype
        || !(if positions == 1 {
            inference_vulkan::FlashAttn::supports_decode(heads, kv_heads, head_size)
        } else {
            inference_vulkan::FlashAttn::supports(heads, kv_heads, head_size)
        })
        || (op.causal && keys < positions)
        || (op.sinks.is_some() && positions != 1)
    {
        return Ok(None);
    }
    let device = op.q.device().as_vulkan_device()?.clone();
    // a mask shared by every batch and head, as one (positions, keys) matrix
    let mask = match op.mask {
        Some(m) => {
            let dims = m.dims();
            let rank = dims.len();
            let leading_ones = dims[..rank.saturating_sub(2)].iter().all(|&d| d == 1);
            if !matches!(m.dtype(), DType::F32 | DType::BF16 | DType::F16)
                || rank < 2
                || !leading_ones
            {
                return Ok(None);
            }
            let m = m.reshape((dims[rank - 2], dims[rank - 1]))?;
            Some(m.broadcast_as((positions, keys))?.contiguous()?)
        }
        None => None,
    };
    // decode and the matrix-core prompt kernel read 16-bit operands and write the output's dtype themselves; the other
    // prompt kernel takes them widened (exactly) to f32, its f32 output rounded back once
    let half = half_of(dtype).filter(|_| {
        positions == 1
            || inference_vulkan::FlashAttn::supports_half_prompt(
                &device.context,
                heads,
                kv_heads,
                head_size,
            )
    });
    let operand = |t: &Tensor| match half {
        Some(_) => t.contiguous(),
        None => t.to_dtype(f32)?.contiguous(),
    };
    // a decode reads a narrowed cache's keys and values where they lie
    let in_place = if positions == 1 {
        decode_key_stride(op.k).filter(|&s| decode_key_stride(op.v) == Some(s))
    } else {
        None
    };
    let q = operand(op.q)?;
    let read = q.dtype();
    let qb = bound(&q, read)?;
    let (kb, vb) = if in_place.is_some() {
        (bound_strided(op.k, read)?, bound_strided(op.v, read)?)
    } else {
        (bound(&operand(op.k)?, read)?, bound(&operand(op.v)?, read)?)
    };
    let mb = mask.as_ref().map(|m| bound(m, m.dtype())).transpose()?;
    if [qb.1, kb.1, vb.1].iter().any(|o| o % 4 != 0) {
        return Ok(None);
    }
    let count = batch * heads * positions * head_size;
    let out_dtype = if half.is_some() { dtype } else { f32 };
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * out_dtype.size_in_bytes())?),
        device: device.clone(),
        count,
        dtype: out_dtype,
    };
    let sinks = sinks_bound(op.sinks, op.q.device())?;
    let piece = inference_vulkan::FlashAttn::piece_positions(heads, keys, head_size);
    // a piece a record, so the stream submits between them
    for first in (0..positions).step_by(piece) {
        device
            .context
            .record(|r| {
                r.flash_attn(&inference_vulkan::FlashAttn {
                    batch,
                    heads,
                    kv_heads,
                    positions,
                    keys,
                    head_size,
                    scale: op.scale,
                    causal: op.causal,
                    first,
                    count: piece.min(positions - first),
                    q: (&qb.0, qb.1),
                    k: (&kb.0, kb.1),
                    v: (&vb.0, vb.1),
                    mask: mb.as_ref().map(|m| (&m.0, m.1)),
                    mask_half: mask.as_ref().and_then(|m| half_of(m.dtype())),
                    out: &out.buffer,
                    half,
                    sinks: sinks.as_ref().map(sinks_op),
                    softcap: op.softcap,
                    key_stride: in_place.unwrap_or(keys),
                })
            })
            .map_err(vk_err)?;
    }
    Ok(Some(
        tensor_of(out, (batch, heads, positions, head_size)).to_dtype(dtype)?,
    ))
}

fn bhsd_bound(t: &Tensor, cols: usize, align: usize) -> Result<(Arc<Buffer>, usize, usize, usize)> {
    let stride = t.stride();
    let off = t.layout().start_offset();
    if stride.len() == 4
        && stride[3] == 1
        && stride[2] == cols
        && off.is_multiple_of(align)
        && stride[1].is_multiple_of(align)
        && stride[0].is_multiple_of(align)
        && let crate::Storage::Vulkan(s) = &*t.storage()
    {
        return Ok((s.buffer.clone(), off, stride[1], stride[0]));
    }
    let c = t.contiguous()?;
    let (buf, off) = bound(&c, c.dtype())?;
    let stride = c.stride();
    Ok((buf, off, stride[1], stride[0]))
}

pub(crate) fn paged_prompt_attn(op: &crate::vulkan::PagedPromptAttn<'_>) -> Result<Option<Tensor>> {
    let (batch, heads, positions, head_size) = op.q.dims4()?;
    let (k_batch, kv_heads, keys, k_head) = op.k.dims4()?;
    if k_batch != batch
        || k_head != head_size
        || op.v.dims() != op.k.dims()
        || positions < 2
        || keys < positions
        || !head_size.is_multiple_of(PAGED_X_F32)
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
    {
        return Ok(None);
    }
    let device = op.q.device();
    let vk_dev = device.as_vulkan_device()?;
    let context = &vk_dev.context;
    // Fast path on NV_cooperative_matrix2: read Q, K, V directly in (batch, heads, seq, head_size) layout without
    // allocating/filling a paged cache or transposing Q, K, V, or O.
    if context.takes_flash_prompt_cm2(head_size)
        && computed(op.q.dtype())
        && computed(op.k.dtype())
        && op.k.dtype() == op.v.dtype()
    {
        let (qb, q_off, q_hs, q_bs) = bhsd_bound(op.q, head_size, PAGED_X_F32)?;
        let (kb, k_off, k_hs, k_bs) = bhsd_bound(op.k, head_size, PAGED_X_F16)?;
        let (vb, v_off, v_hs, v_bs) = bhsd_bound(op.v, head_size, PAGED_X_F16)?;
        let sinks = sinks_bound(op.sinks, device)?;
        let out_dtype = op.q.dtype();
        let out_batch_elems = heads * positions * head_size;
        let count = batch * out_batch_elems;
        let out = VulkanStorage {
            buffer: Arc::new(vk_dev.buffer(count * out_dtype.size_in_bytes())?),
            device: vk_dev.clone(),
            count,
            dtype: out_dtype,
        };
        let partials =
            inference_vulkan::FlashPromptCm2::partials_bytes(positions, heads, head_size, keys)
                .map(|bytes| vk_dev.buffer(bytes).map(Arc::new))
                .transpose()?;
        context
            .record(|r| {
                for b in 0..batch {
                    r.flash_prompt_cm2(&inference_vulkan::FlashPromptCm2 {
                        heads,
                        kv_heads,
                        head_size,
                        rows: positions,
                        keys,
                        window: op.window,
                        scale: op.scale,
                        q: (&qb, q_off + b * q_bs),
                        q_head_stride: q_hs,
                        q_half: half_of(op.q.dtype()),
                        k: (&kb, k_off + b * k_bs),
                        k_head_stride: k_hs,
                        k_half: half_of(op.k.dtype()),
                        v: (&vb, v_off + b * v_bs),
                        v_head_stride: v_hs,
                        v_half: half_of(op.v.dtype()),
                        partials: partials.as_ref(),
                        out: (&out.buffer, b * out_batch_elems),
                        out_half: half_of(out_dtype),
                        sinks: sinks.as_ref().map(sinks_op),
                        softcap: op.softcap,
                        bidirectional: op.bidirectional,
                    })?;
                }
                Ok(())
            })
            .map_err(vk_err)?;
        return Ok(Some(tensor_of(out, (batch, heads, positions, head_size))));
    }
    if op.bidirectional && head_size > PROMPT_BIDIRECTIONAL_MAX_HEAD {
        return Ok(None);
    }
    // the matrix-core kernels stage keys and values as f16 whatever the cache, and read an f16 one on cm2
    let f16 = context.has_matrix_cores();
    let (x, dtype) = if f16 {
        (PAGED_X_F16, DType::F16)
    } else {
        (PAGED_X_F32, DType::F32)
    };
    let shape = inference_vulkan::CacheShape {
        kv_heads,
        head_size,
        block_size: PROMPT_CACHE_BLOCK,
        x,
        f16,
        quant: None,
    };
    if !head_size.is_multiple_of(x) || !context.takes_paged_prefill(shape, heads) {
        return Ok(None);
    }
    // the contiguous flash kernels beat the paged ones off cm2, the copy into the cache included (a prompt's sinks are
    // the paged ones' alone)
    if op.window.is_none()
        && op.sinks.is_none()
        && inference_vulkan::FlashAttn::supports(heads, kv_heads, head_size)
        && !context.prompt_attention_cm2(shape)
    {
        return Ok(None);
    }
    let blocks = keys.div_ceil(PROMPT_CACHE_BLOCK);
    let table = crate::vulkan::identity_u32(device, blocks)?;
    // i64 as the write takes them: a u32 conversion would round trip through the host
    let slots = Tensor::arange(0i64, keys as i64, device)?;
    let mut outs = Vec::with_capacity(batch);
    for b in 0..batch {
        let key_cache = Tensor::zeros(
            (blocks, kv_heads, head_size / x, PROMPT_CACHE_BLOCK, x),
            dtype,
            device,
        )?;
        let value_cache = Tensor::zeros(
            (blocks, kv_heads, head_size, PROMPT_CACHE_BLOCK),
            dtype,
            device,
        )?;
        // (keys, kv_heads, head_size) rows, as a model writes its cache
        let rows = |t: &Tensor| t.get(b)?.transpose(0, 1)?.contiguous();
        paged_cache_write(&rows(op.k)?, &rows(op.v)?, &key_cache, &value_cache, &slots)?;
        let q = op.q.get(b)?.transpose(0, 1)?.contiguous()?;
        let out = paged_prefill(&crate::vulkan::PagedPrefill {
            q: &q,
            window: op.window,
            key_cache: &key_cache,
            value_cache: &value_cache,
            block_table: &table,
            context: keys,
            scale: op.scale,
            keep: None,
            sinks: op.sinks,
            softcap: op.softcap,
            bidirectional: op.bidirectional,
        })?;
        outs.push(out.transpose(0, 1)?.unsqueeze(0)?);
    }
    Tensor::cat(&outs, 0)?
        .to_dtype(op.q.dtype())?
        .contiguous()
        .map(Some)
}

// a strided operand's buffer and start, where its last two dims are contiguous rows of `cols`
fn rows_bound(t: &Tensor, cols: usize) -> Option<(Arc<Buffer>, usize, [usize; 2])> {
    let stride = t.stride();
    if t.dtype() != DType::F32 || stride.len() != 4 || stride[3] != 1 || stride[2] != cols {
        return None;
    }
    match &*t.storage() {
        crate::Storage::Vulkan(s) => Some((
            s.buffer.clone(),
            t.layout().start_offset(),
            [stride[0], stride[1]],
        )),
        _ => None,
    }
}

pub(crate) fn biased_decode(op: &crate::vulkan::BiasedDecode<'_>) -> Result<Option<Tensor>> {
    let (q, k, v, bias) = (op.q, op.k, op.v, op.bias);
    let (batch, heads, positions, head_size) = q.dims4()?;
    let (k_batch, kv_heads, keys, k_head) = k.dims4()?;
    let (b_batch, b_heads, columns) = bias.dims3()?;
    if positions != 1
        || k_batch != batch
        || k_head != head_size
        || v.dims() != k.dims()
        || (b_batch, b_heads) != (batch, heads)
        || columns == 0
        || !inference_vulkan::FlashAttn::supports(heads, kv_heads, head_size)
    {
        return Ok(None);
    }
    let (Some(kb), Some(vb)) = (rows_bound(k, head_size), rows_bound(v, head_size)) else {
        return Ok(None);
    };
    if kb.2 != vb.2 || [kb.1, vb.1].iter().any(|o| o % 4 != 0) {
        return Ok(None);
    }
    let q = q.to_dtype(DType::F32)?.contiguous()?;
    let bias = bias.to_dtype(DType::F32)?.contiguous()?;
    let (qb, bb) = (bound(&q, DType::F32)?, bound(&bias, DType::F32)?);
    if qb.1 % 4 != 0 {
        return Ok(None);
    }
    let device = q.device().as_vulkan_device()?.clone();
    let count = batch * heads * head_size;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * 4)?),
        device: device.clone(),
        count,
        dtype: DType::F32,
    };
    device
        .context
        .record(|r| {
            r.biased_decode(&inference_vulkan::BiasedDecode {
                batch,
                heads,
                kv_heads,
                keys,
                head_size,
                kv_head_stride: kb.2[1],
                kv_batch_stride: kb.2[0],
                extent: columns - 1,
                window: op.window,
                scale: op.scale,
                q: (&qb.0, qb.1),
                k: (&kb.0, kb.1),
                v: (&vb.0, vb.1),
                bias: (&bb.0, bb.1),
                out: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    Ok(Some(tensor_of(out, (batch, heads, 1, head_size))))
}

// a 16-bit query over a rotated cache: read by the query's rotation, its output written 16-bit by the unrotation
// a sink score a head, bound in its float dtype (else widened)
type BoundSinks = ((Arc<inference_vulkan::Buffer>, usize), Option<Half>);

fn sinks_bound(sinks: Option<&Tensor>, device: &crate::Device) -> Result<Option<BoundSinks>> {
    let Some(sinks) = sinks else {
        return Ok(None);
    };
    let sinks = sinks.to_device(device)?;
    let sinks = match half_of(sinks.dtype()) {
        Some(_) => sinks.contiguous()?,
        None => sinks.to_dtype(DType::F32)?.contiguous()?,
    };
    let half = half_of(sinks.dtype());
    Ok(Some((bound(&sinks, sinks.dtype())?, half)))
}

fn sinks_op(s: &BoundSinks) -> inference_vulkan::Sinks<'_> {
    inference_vulkan::Sinks {
        scores: (&s.0.0, s.0.1),
        half: s.1,
    }
}

fn rotated_half(q: &Tensor, shape: &inference_vulkan::CacheShape) -> Option<Half> {
    half_of(q.dtype()).filter(|_| shape.rotated())
}

// the query bound for a rotation or an f32 kernel: 16-bit as it is where `rotated_half`, else widened
fn query_for(q: &Tensor, rotated: Option<Half>) -> Result<(Arc<inference_vulkan::Buffer>, usize)> {
    match rotated {
        Some(_) => bound(&q.contiguous()?, q.dtype()),
        None => bound(&widened(q)?, DType::F32),
    }
}

// the 16-bit output (the query's dtype) an unrotation narrows into where `rotated_half`
fn narrowed_out(
    device: &VulkanDevice,
    count: usize,
    q: &Tensor,
    rotated: Option<Half>,
) -> Result<Option<VulkanStorage>> {
    rotated
        .map(|_| -> Result<VulkanStorage> {
            Ok(VulkanStorage {
                buffer: Arc::new(device.buffer(count * 2)?),
                device: device.clone(),
                count,
                dtype: q.dtype(),
            })
        })
        .transpose()
}

// attention's output over a quantized cache, rotated back out of the cache's space in place, or as 16-bit into
// `narrow` (a rotated cache's only)
fn unrotate(
    r: &inference_vulkan::Recorder<'_>,
    shape: &inference_vulkan::CacheShape,
    out: &Arc<inference_vulkan::Buffer>,
    count: usize,
    narrow: Option<&VulkanStorage>,
) -> std::result::Result<(), inference_vulkan::Error> {
    match narrow.and_then(|n| Some((&n.buffer, half_of(n.dtype)?))) {
        Some((narrow, half)) => r.hadamard_32(
            (out, 0),
            (narrow, 0),
            count,
            inference_vulkan::HadamardHalves::To(half),
        ),
        None if shape.rotated() => r.hadamard_32(
            (out, 0),
            (out, 0),
            count,
            inference_vulkan::HadamardHalves::None,
        ),
        None => Ok(()),
    }
}

pub(crate) fn takes_paged_heads(
    device: &crate::Device,
    heads: usize,
    kv_heads: usize,
    head_size: usize,
) -> Result<bool> {
    let shape = inference_vulkan::CacheShape {
        kv_heads,
        head_size,
        block_size: PROMPT_CACHE_BLOCK,
        x: PAGED_X_F16,
        f16: true,
        quant: None,
    };
    let context = &device.as_vulkan_device()?.context;
    Ok(head_size.is_multiple_of(PAGED_X_F16) && context.takes_paged_prefill(shape, heads))
}

pub(crate) fn paged_prefill(op: &crate::vulkan::PagedPrefill<'_>) -> Result<Tensor> {
    let unified = op.q.device().as_vulkan_device()?.context.is_unified();
    let work = if unified {
        PAGED_PREFILL_WORK_PER_SUBMIT
    } else {
        usize::MAX
    };
    paged_prefill_in_pieces(op, work)
}

fn paged_prefill_in_pieces(
    op: &crate::vulkan::PagedPrefill<'_>,
    work_per_submit: usize,
) -> Result<Tensor> {
    let (rows, heads, head_size) = op.q.dims3()?;
    let shape = cache_shape(op.key_cache, op.value_cache, head_size)?;
    let f32 = DType::F32;
    let device = op.q.device().as_vulkan_device()?.clone();
    let table = op
        .block_table
        .to_device(op.q.device())?
        .to_dtype(DType::U32)?
        .contiguous()?;
    let rot = rotated_half(op.q, &shape);
    // an unrotated 16-bit query is read as it is, its output written in its dtype
    let half = half_of(op.q.dtype()).filter(|_| !shape.rotated());
    let row_work = (op.context * heads * head_size).max(1);
    let piece = (work_per_submit / row_work)
        .max(1)
        .next_multiple_of(PAGED_PREFILL_MIN_PIECE_ROWS)
        .min(rows.max(1));
    let (kc, vc, tb) = (
        bound(op.key_cache, op.key_cache.dtype())?,
        bound(op.value_cache, op.value_cache.dtype())?,
        bound(&table, DType::U32)?,
    );
    let keep = op
        .keep
        .map(|k| -> Result<_> {
            let (keep_rows, words) = k.dims2()?;
            if keep_rows != rows {
                crate::bail!("a prefill of {rows} rows with keep bits of {keep_rows}");
            }
            Ok((bound(&k.contiguous()?, DType::U32)?, words))
        })
        .transpose()?;
    let count = rows * heads * head_size;
    let out_dtype = if half.is_some() { op.q.dtype() } else { f32 };
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * out_dtype.size_in_bytes())?),
        device: device.clone(),
        count,
        dtype: out_dtype,
    };
    let narrow = narrowed_out(&device, count, op.q, rot)?;
    // a long prompt over a quantized cache: its context as f16 once (still rotated, as the query is), then the f16 kernel
    let f16_shape = inference_vulkan::CacheShape {
        x: PAGED_X_F16,
        f16: true,
        quant: None,
        ..shape
    };
    let copy_bytes = inference_vulkan::KvDequantF16::bytes(&shape, op.context);
    let (run_shape, kc, vc, tb) = if shape.quant.is_some()
        && rows >= DEQUANT_PREFILL_MIN_ROWS
        && 2 * copy_bytes <= DEQUANT_PREFILL_MAX_BYTES
        && device.context().prompt_attention_cm2(f16_shape)
    {
        let (k16, v16) = (
            Arc::new(device.buffer(copy_bytes)?),
            Arc::new(device.buffer(copy_bytes)?),
        );
        device
            .context
            .record(|r| {
                r.kv_dequant_f16(&inference_vulkan::KvDequantF16 {
                    shape,
                    positions: op.context,
                    key_cache: &kc.0,
                    value_cache: &vc.0,
                    block_table: (&tb.0, tb.1),
                    key_out: &k16,
                    value_out: &v16,
                })
            })
            .map_err(vk_err)?;
        let identity =
            crate::vulkan::identity_u32(op.q.device(), op.context.div_ceil(shape.block_size))?;
        (f16_shape, (k16, 0), (v16, 0), bound(&identity, DType::U32)?)
    } else {
        (shape, kc, vc, tb)
    };
    // If `op.q` is already contiguous (heads, rows, head_size) transposed to (rows, heads, head_size) and cm2 runs
    // the call in one piece without rotation, read Q and write O directly in head-major order (no Q/O transpose copies).
    let head_major = rows > 1
        && heads > 1
        && !shape.rotated()
        && piece >= rows
        && computed(op.q.dtype())
        && op.q.stride() == [head_size, rows * head_size, 1]
        && op.q.layout().start_offset().is_multiple_of(PAGED_X_F32)
        && device.context().prompt_attention_cm2(run_shape);
    let q = if head_major {
        match &*op.q.storage() {
            crate::Storage::Vulkan(s) => (s.buffer.clone(), op.q.layout().start_offset()),
            _ => crate::bail!("expected Vulkan storage for paged_prefill query"),
        }
    } else {
        let q = match half {
            Some(_) => bound(&op.q.contiguous()?, op.q.dtype())?,
            None => query_for(op.q, rot)?,
        };
        rotated_query(&device, &shape, q, count, rot)?
    };
    // rows [r0, r1) over the first `context - rows + r1` positions see the keys they would in one call (all of them
    // bidirectionally)
    let row_len = heads * head_size;
    let sinks = sinks_bound(op.sinks, op.q.device())?;
    for r0 in (0..rows).step_by(piece) {
        let r1 = (r0 + piece).min(rows);
        let context = if op.bidirectional {
            op.context
        } else {
            op.context - rows + r1
        };
        let partials = Arc::new(
            device.buffer(inference_vulkan::PagedPrefill::partials_bytes(
                r1 - r0,
                heads,
                head_size,
                context,
            ))?,
        );
        device
            .context
            .record(|r| {
                r.paged_prefill(&inference_vulkan::PagedPrefill {
                    shape: run_shape,
                    window: op.window,
                    rows: r1 - r0,
                    heads,
                    context,
                    scale: op.scale,
                    q: (&q.0, q.1 + r0 * row_len),
                    key_cache: &kc.0,
                    value_cache: &vc.0,
                    block_table: (&tb.0, tb.1),
                    partials: &partials,
                    out: (&out.buffer, r0 * row_len),
                    keep: keep
                        .as_ref()
                        .map(|(k, words)| ((&k.0, k.1 + r0 * words), *words)),
                    half,
                    sinks: sinks.as_ref().map(sinks_op),
                    softcap: op.softcap,
                    bidirectional: op.bidirectional,
                    head_major,
                })
            })
            .map_err(vk_err)?;
    }
    device
        .context
        .record(|r| unrotate(r, &shape, &out.buffer, count, narrow.as_ref()))
        .map_err(vk_err)?;
    match narrow {
        Some(narrow) => Ok(tensor_of(narrow, (rows, heads, head_size))),
        None if head_major => tensor_of(out, (heads, rows, head_size))
            .transpose(0, 1)?
            .to_dtype(op.q.dtype()),
        None => tensor_of(out, (rows, heads, head_size)).to_dtype(op.q.dtype()),
    }
}

pub(crate) fn penalize(
    logits: &Tensor,
    entries: &[[u32; 4]],
    frequency: f32,
    presence: f32,
    repetition: f32,
) -> Result<Tensor> {
    let (_, vocab) = logits.dims2()?;
    // a fresh f32 copy, so the model's logits stay as they were and penalties keep f32 precision
    let out = if logits.dtype() == DType::F32 {
        logits.contiguous()?.copy()?
    } else if computed(logits.dtype()) {
        widened(logits)?
    } else {
        crate::bail!(
            "a Vulkan kernel takes F32, BF16 or F16, got {:?}",
            logits.dtype()
        );
    };
    if entries.is_empty() {
        return Ok(out);
    }
    let flat: Vec<u32> = entries.iter().flatten().copied().collect();
    let entries_t = Tensor::from_vec(flat, entries.len() * 4, logits.device())?;
    let (x, x_off) = bound(&out, DType::F32)?;
    let (e, e_off) = bound(&entries_t, DType::U32)?;
    let device = logits.device().as_vulkan_device()?.clone();
    device
        .context
        .record(|r| {
            r.penalize(&inference_vulkan::Penalize {
                vocab,
                count: entries.len(),
                logits: (&x, x_off),
                entries: (&e, e_off),
                frequency,
                presence,
                repetition,
            })
        })
        .map_err(vk_err)?;
    Ok(out)
}

pub(crate) fn ranked_top_k(logits: &Tensor, temperature: f64) -> Result<Tensor> {
    const _: () = assert!(crate::vulkan::RANKED_TOP_K == inference_vulkan::RankedTopK::K);
    let (rows, vocab) = logits.dims2()?;
    let logits = logits.contiguous()?;
    if !computed(logits.dtype()) {
        crate::bail!(
            "a Vulkan kernel takes F32, BF16 or F16, got {:?}",
            logits.dtype()
        );
    }
    let half = half_of(logits.dtype());
    let (x, x_off) = bound(&logits, logits.dtype())?;
    let device = logits.device().as_vulkan_device()?.clone();
    let count = rows * inference_vulkan::RankedTopK::row_floats();
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * 4)?),
        device: device.clone(),
        count,
        dtype: DType::F32,
    };
    let scratch =
        Arc::new(device.buffer(inference_vulkan::RankedTopK::scratch_bytes(rows, vocab))?);
    device
        .context
        .record(|r| {
            r.ranked_top_k(&inference_vulkan::RankedTopK {
                rows,
                vocab,
                inv_temperature: (1.0 / temperature) as f32,
                logits: (&x, x_off),
                half,
                scratch: &scratch,
                out: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    Ok(tensor_of(
        out,
        (rows, inference_vulkan::RankedTopK::row_floats()),
    ))
}

pub(crate) fn ms_deform_attn(
    value: &Tensor,
    loc: &Tensor,
    attn: &Tensor,
    levels: &[(usize, usize)],
) -> Result<Tensor> {
    if levels.is_empty() || levels.len() > inference_vulkan::MsDeformAttn::MAX_LEVELS {
        crate::bail!(
            "ms_deform_attn supports 1..={} levels, got {}",
            inference_vulkan::MsDeformAttn::MAX_LEVELS,
            levels.len()
        );
    }
    let (b, s, h, d) = value.dims4()?;
    let ld = loc.dims();
    let [lb, q, lh, l, p, two] = ld[..] else {
        crate::bail!("ms_deform_attn: loc must be rank 6, got {ld:?}");
    };
    if lb != b || lh != h || l != levels.len() || two != 2 || attn.dims() != [b, q, h, l, p] {
        crate::bail!(
            "ms_deform_attn: shape mismatch {:?} {:?} {:?}",
            value.dims(),
            loc.dims(),
            attn.dims()
        );
    }
    let dtype = value.dtype();
    if !computed(dtype) || loc.dtype() != dtype || attn.dtype() != dtype {
        crate::bail!(
            "ms_deform_attn takes matching F32, BF16 or F16 tensors, got {:?}, {:?}, {:?}",
            dtype,
            loc.dtype(),
            attn.dtype()
        );
    }
    let (value, loc, attn) = (value.contiguous()?, loc.contiguous()?, attn.contiguous()?);
    let half = half_of(dtype);
    let (v, v_off) = bound(&value, dtype)?;
    let (l_buf, loc_off) = bound(&loc, dtype)?;
    let (a_buf, attn_off) = bound(&attn, dtype)?;
    let device = value.device().as_vulkan_device()?.clone();
    let count = b * q * h * d;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(count * dtype.size_in_bytes()))?),
        device: device.clone(),
        count,
        dtype,
    };
    device
        .context
        .record(|r| {
            r.ms_deform_attn(&inference_vulkan::MsDeformAttn {
                b,
                s,
                q,
                h,
                d,
                p,
                levels,
                v: (&v, v_off),
                loc: (&l_buf, loc_off),
                attn: (&a_buf, attn_off),
                half,
                out: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    Ok(tensor_of(out, (b, q, h * d)))
}

pub(crate) fn mask_to_box(masks: &Tensor, h: usize, w: usize) -> Result<Tensor> {
    let (b, q, n) = masks.dims3()?;
    if n != h * w {
        crate::bail!("mask_to_box: {n} pixels for a {h}x{w} grid");
    }
    let masks = if masks.dtype() == DType::F32 {
        masks.contiguous()?
    } else if computed(masks.dtype()) {
        widened(masks)?
    } else {
        crate::bail!(
            "a Vulkan kernel takes F32, BF16 or F16, got {:?}",
            masks.dtype()
        );
    };
    let (m, m_off) = bound(&masks, DType::F32)?;
    let device = masks.device().as_vulkan_device()?.clone();
    let rows = b * q;
    let count = rows * 4;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(word_bytes(count * 4))?),
        device: device.clone(),
        count,
        dtype: DType::F32,
    };
    device
        .context
        .record(|r| {
            r.mask_to_box(&inference_vulkan::MaskToBox {
                rows,
                h,
                w,
                masks: (&m, m_off),
                out: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    Ok(tensor_of(out, (b, q, 4)))
}

pub(crate) fn ranked_draw(packed: &Tensor, params: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let k = inference_vulkan::RankedTopK::K;
    let (rows, width) = packed.dims2()?;
    if width != inference_vulkan::RankedTopK::row_floats()
        || params.dims2()? != (rows, inference_vulkan::RankedDraw::PARAM_WORDS)
    {
        crate::bail!(
            "a ranked draw takes packed (rows, {}) and params (rows, {}), got {:?} and {:?}",
            inference_vulkan::RankedTopK::row_floats(),
            inference_vulkan::RankedDraw::PARAM_WORDS,
            packed.dims(),
            params.dims()
        );
    }
    let (packed, params) = (packed.contiguous()?, params.contiguous()?);
    let (p, p_off) = bound(&packed, DType::F32)?;
    let (q, q_off) = bound(&params, DType::U32)?;
    let device = packed.device().as_vulkan_device()?.clone();
    let storage = |count: usize, dtype: DType| -> Result<VulkanStorage> {
        Ok(VulkanStorage {
            buffer: Arc::new(device.buffer(count * 4)?),
            device: device.clone(),
            count,
            dtype,
        })
    };
    let (ids, probs, tokens) = (
        storage(rows * k, DType::U32)?,
        storage(rows * k, DType::F32)?,
        storage(rows, DType::U32)?,
    );
    device
        .context
        .record(|r| {
            r.ranked_draw(&inference_vulkan::RankedDraw {
                rows,
                packed: (&p, p_off),
                params: (&q, q_off),
                ids: &ids.buffer,
                probs: &probs.buffer,
                tokens: &tokens.buffer,
            })
        })
        .map_err(vk_err)?;
    Ok((
        tensor_of(ids, (rows, k)),
        tensor_of(probs, (rows, k)),
        tensor_of(tokens, (rows,)),
    ))
}

pub(crate) fn takes_qsa_rows(key_cache: &Tensor, value_cache: &Tensor, head_size: usize) -> bool {
    let Ok(device) = key_cache.device().as_vulkan_device() else {
        return false;
    };
    cache_shape(key_cache, value_cache, head_size)
        .is_ok_and(|shape| device.context().takes_qsa_rows(shape))
}

pub(crate) fn qsa_rows_attention(op: &crate::vulkan::QsaRows<'_>) -> Result<Option<Tensor>> {
    let (rows, heads, head_size) = op.q.dims3()?;
    let shape = cache_shape(op.key_cache, op.value_cache, head_size)?;
    let device = op.q.device().as_vulkan_device()?.clone();
    if !device.context().takes_qsa_rows(shape) {
        return Ok(None);
    }
    let (table_rows, table_width) = op.block_tables.dims2()?;
    // one table row read by every row
    let table_width = if table_rows == 1 { 0 } else { table_width };
    let (_, width) = op.cells.dims2()?;
    let u32s = |t: &Tensor| -> Result<Tensor> { t.to_dtype(DType::U32)?.contiguous() };
    let (tables, cells, kept) = (u32s(op.block_tables)?, u32s(op.cells)?, u32s(op.kept)?);
    let rot = rotated_half(op.q, &shape);
    let (q, kc, vc) = (
        query_for(op.q, rot)?,
        bound(op.key_cache, op.key_cache.dtype())?,
        bound(op.value_cache, op.value_cache.dtype())?,
    );
    let (tb, cb, kb) = (
        bound(&tables, DType::U32)?,
        bound(&cells, DType::U32)?,
        bound(&kept, DType::U32)?,
    );
    let count = rows * heads * head_size;
    let q = rotated_query(&device, &shape, q, count, rot)?;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * 4)?),
        device: device.clone(),
        count,
        dtype: DType::F32,
    };
    let narrow = narrowed_out(&device, count, op.q, rot)?;
    let partials = Arc::new(
        device.buffer(inference_vulkan::QsaRowsAttention::partials_bytes(
            rows, heads, head_size, width,
        ))?,
    );
    let ran = device
        .context
        .record(|r| {
            let ran = r.qsa_rows_attention(&inference_vulkan::QsaRowsAttention {
                shape,
                rows,
                heads,
                width,
                table_width,
                scale: op.scale,
                q: (&q.0, q.1),
                key_cache: &kc.0,
                value_cache: &vc.0,
                block_table: (&tb.0, tb.1),
                cells: (&cb.0, cb.1),
                kept: (&kb.0, kb.1),
                partials: &partials,
                out: (&out.buffer, 0),
            })?;
            if ran {
                unrotate(r, &shape, &out.buffer, count, narrow.as_ref())?;
            }
            Ok(ran)
        })
        .map_err(vk_err)?;
    if !ran {
        return Ok(None);
    }
    Ok(Some(match narrow {
        Some(narrow) => tensor_of(narrow, (rows, heads, head_size)),
        None => tensor_of(out, (rows, heads, head_size)).to_dtype(op.q.dtype())?,
    }))
}

pub(crate) fn paged_decode(op: &crate::vulkan::PagedDecode<'_>) -> Result<Tensor> {
    let (seqs, heads, head_size) = op.q.dims3()?;
    let shape = cache_shape(op.key_cache, op.value_cache, head_size)?;
    let (_, max_blocks) = op.block_tables.dims2()?;
    // sized by the tables' (bucketed) width, not the live lengths, so a captured step replays across its bucket
    let max_context = max_blocks * shape.block_size;
    let f32 = DType::F32;
    let device = op.q.device().as_vulkan_device()?.clone();
    let on_device = |t: &Tensor| -> Result<Tensor> {
        t.to_device(op.q.device())?
            .to_dtype(DType::U32)?
            .contiguous()
    };
    let (tables, lens) = (on_device(op.block_tables)?, on_device(op.context_lens)?);
    // a 16-bit query read and its output written as they are; a rotated quantized cache's rotations read and write 16-bit
    // ones around its f32 attention
    let half = half_of(op.q.dtype()).filter(|_| !shape.rotated());
    let rot = rotated_half(op.q, &shape);
    let dtype = if half.is_some() { op.q.dtype() } else { f32 };
    let q = if half.is_some() || rot.is_some() {
        op.q.contiguous()?
    } else {
        widened(op.q)?
    };
    let (q, kc, vc) = (
        bound(&q, if rot.is_some() { op.q.dtype() } else { dtype })?,
        bound(op.key_cache, op.key_cache.dtype())?,
        bound(op.value_cache, op.value_cache.dtype())?,
    );
    let (tb, lb) = (bound(&tables, DType::U32)?, bound(&lens, DType::U32)?);
    let sinks = sinks_bound(op.sinks, op.q.device())?;
    let count = seqs * heads * head_size;
    let q = rotated_query(&device, &shape, q, count, rot)?;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(count * dtype.size_in_bytes())?),
        device: device.clone(),
        count,
        dtype,
    };
    let narrow = narrowed_out(&device, count, op.q, rot)?;
    let partials = Arc::new(device.buffer(inference_vulkan::PagedDecode::partials_bytes(
        &device.context,
        seqs,
        heads,
        head_size,
        max_context,
    ))?);
    device
        .context
        .record(|r| {
            r.paged_decode(&inference_vulkan::PagedDecode {
                shape,
                window: op.window,
                seqs,
                heads,
                max_blocks,
                max_context,
                scale: op.scale,
                q: (&q.0, q.1),
                key_cache: &kc.0,
                value_cache: &vc.0,
                block_tables: (&tb.0, tb.1),
                context_lens: (&lb.0, lb.1),
                partials: &partials,
                out: &out.buffer,
                half,
                sinks: sinks.as_ref().map(sinks_op),
                softcap: op.softcap,
            })?;
            unrotate(r, &shape, &out.buffer, count, narrow.as_ref())
        })
        .map_err(vk_err)?;
    match narrow {
        Some(narrow) => Ok(tensor_of(narrow, (seqs, heads, head_size))),
        None => tensor_of(out, (seqs, heads, head_size)).to_dtype(op.q.dtype()),
    }
}

// the stride between batches of a matmul operand whose batch dims (all but its last two) collapse into one
fn batch_stride(l: &Layout, batch: usize) -> Option<usize> {
    if batch == 1 {
        return Some(0);
    }
    let batch_dims = l.dims().len().saturating_sub(2);
    // a dim of one has any stride
    let mut dims = std::iter::zip(l.dims(), l.stride())
        .take(batch_dims)
        .filter(|&(&dim, _)| dim != 1)
        .rev();
    let (&inner, &stride) = dims.next()?;
    let mut span = inner * stride;
    for (&dim, &outer) in dims {
        if outer != span {
            return None;
        }
        span *= dim;
    }
    Some(stride)
}

/// `xs`'s rows of `k` (laid out by `l`, contiguous) times the `n x k` weight of `ty` blocks in `weights`, transposed,
/// in one matvec reading the weight once.
pub(crate) fn quantized_mat_vec(
    xs: &VulkanStorage,
    l: &Layout,
    weights: &Arc<Buffer>,
    ty: BlockType,
    n: usize,
    k: usize,
) -> Result<VulkanStorage> {
    let rows = l.shape().elem_count() / k;
    let half = half_of(xs.dtype());
    let out = xs.empty(rows * n, xs.dtype())?;
    let weights: Arc<dyn Bound> = weights.clone();
    let residual = crate::residual::residual_activations();
    let scratch = Arc::new(xs.device.buffer(MatVec::scratch_bytes(rows, k, residual))?);
    xs.device
        .context
        .record(|r| {
            r.mat_vec(&MatVec {
                ty,
                weights: &weights,
                rows: n,
                cols: k,
                x: &xs.buffer,
                x_offset: l.start_offset(),
                y: &out.buffer,
                y_offset: 0,
                x_rows: rows,
                scratch: &scratch,
                residual,
                x_half: half,
                y_half: half,
            })
        })
        .map_err(vk_err)?;
    Ok(out)
}

/// [`BlockWeight::glu_mat_vec`](crate::vulkan::BlockWeight::glu_mat_vec)'s kernel, `None` past a decode's rows.
pub(crate) fn glu_mat_vec(
    xs: &Tensor,
    (gate, up): (&Arc<Buffer>, &Arc<Buffer>),
    ty: BlockType,
    (n, k): (usize, usize),
    act: crate::vulkan::GluAct,
    scales: [f32; 2],
) -> Result<Option<Tensor>> {
    let (storage, l) = xs.storage_and_layout();
    let crate::Storage::Vulkan(x) = &*storage else {
        return Ok(None);
    };
    let rows = l.shape().elem_count() / k.max(1);
    if !computed(x.dtype)
        || !l.is_contiguous()
        || l.shape().dims().last() != Some(&k)
        || !(1..=inference_vulkan::MATVEC_MAX_ROWS).contains(&rows)
        || matches!(
            act,
            crate::vulkan::GluAct::SoftcapSilu { .. } | crate::vulkan::GluAct::ClampedSilu { .. }
        )
    {
        return Ok(None);
    }
    let Some((op, _)) = glu_op(act) else {
        return Ok(None);
    };
    let out = x.empty(rows * n, x.dtype)?;
    let residual = crate::residual::residual_activations();
    let scratch = Arc::new(x.device.buffer(MatVec::scratch_bytes(rows, k, residual))?);
    let (gate, up): (Arc<dyn Bound>, Arc<dyn Bound>) = (gate.clone(), up.clone());
    x.device
        .context
        .record(|r| {
            r.glu_mat_vec(&inference_vulkan::GluMatVec {
                ty,
                gate: &gate,
                up: &up,
                act: op,
                scales,
                rows: n,
                cols: k,
                x: &x.buffer,
                x_offset: l.start_offset(),
                y: &out.buffer,
                x_rows: rows,
                scratch: &scratch,
                residual,
                half: half_of(x.dtype),
            })
        })
        .map_err(vk_err)?;
    let mut dims = l.shape().dims().to_vec();
    *dims.last_mut().expect("dims hold k") = n;
    Ok(Some(tensor_of(out, dims)))
}

/// The `count` rows of a `vocab x cols` quantized weight at the u32 `ids` (bound at their element offset).
pub(crate) fn quantized_embedding(
    ids: (&Arc<Buffer>, usize),
    count: usize,
    weights: &Arc<Buffer>,
    ty: BlockType,
    vocab: usize,
    cols: usize,
    device: &VulkanDevice,
) -> Result<VulkanStorage> {
    let len = count * cols;
    let out = VulkanStorage {
        buffer: Arc::new(device.buffer(len * 4)?),
        device: device.clone(),
        count: len,
        dtype: DType::F32,
    };
    let weights: Arc<dyn Bound> = weights.clone();
    device
        .context
        .record(|r| {
            r.embed(&inference_vulkan::Embed {
                ty,
                weights: &weights,
                vocab,
                cols,
                ids,
                count,
                y: &out.buffer,
            })
        })
        .map_err(vk_err)?;
    Ok(out)
}

/// Runs a CPU kernel on the storages' copies, and gives back the Vulkan storage of its result.
macro_rules! on_cpu {
    ($self:ident, $op:expr, |$cpu:ident $(, $other:ident)*| $body:expr) => {{
        crate::vulkan::note_cpu_fallback($op, $self.dtype);
        let _rb = inference_vulkan::kit::readback_span("cpu_fallback");
        let $cpu = $self.cpu()?;
        $(let $other = $other.cpu()?;)*
        let out: CpuStorage = $body?;
        $self.upload(&out)
    }};
}

impl BackendStorage for VulkanStorage {
    type Device = VulkanDevice;

    fn try_clone(&self, _: &Layout) -> Result<Self> {
        if copyable(self.dtype) {
            let out = self.empty(self.count, self.dtype)?;
            self.copy_words(&Layout::contiguous(self.count), &out, 0, &[1])?;
            return Ok(out);
        }
        // bytes (u8, the fp8s) copy as the whole words their buffer is allocated in
        let words = (self.count * self.dtype.size_in_bytes()).div_ceil(CMP_WORD);
        if self.buffer.len() >= words * CMP_WORD {
            let as_words = VulkanStorage {
                buffer: self.buffer.clone(),
                device: self.device.clone(),
                count: words,
                dtype: DType::U32,
            };
            let out = as_words.try_clone(&Layout::contiguous(words))?;
            return Ok(VulkanStorage {
                count: self.count,
                dtype: self.dtype,
                ..out
            });
        }
        on_cpu!(self, "try_clone", |cpu| Ok::<_, crate::Error>(cpu))
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn device(&self) -> &Self::Device {
        &self.device
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        self.cpu()
    }

    fn affine(&self, l: &Layout, mul: f64, add: f64) -> Result<Self> {
        if self.native(l) {
            return self.map_f32(MapOp::Affine, l, None, [mul as f32, add as f32]);
        }
        let whole =
            |v: f64| (v >= 0.0 && v.fract() == 0.0 && v <= f64::from(u32::MAX)).then_some(v as u32);
        if let (DType::U32, Some(mul), Some(add)) = (self.dtype, whole(mul), whole(add))
            && l.shape().rank() <= MAX_DIMS
        {
            return self.map_u32(MapOp::Affine, l, None, [mul, add]);
        }
        on_cpu!(self, "affine", |cpu| cpu.affine(l, mul, add))
    }

    fn powf(&self, l: &Layout, e: f64) -> Result<Self> {
        if self.native(l) {
            return self.map_f32(MapOp::Powf, l, None, [e as f32, 0.0]);
        }
        on_cpu!(self, "powf", |cpu| cpu.powf(l, e))
    }

    fn elu(&self, l: &Layout, alpha: f64) -> Result<Self> {
        if self.native(l) {
            return self.map_f32(MapOp::Elu, l, None, [alpha as f32, 0.0]);
        }
        on_cpu!(self, "elu", |cpu| cpu.elu(l, alpha))
    }

    fn reduce_op(&self, op: ReduceOp, l: &Layout, dims: &[usize]) -> Result<Self> {
        if self.dtype == DType::U8 && self.buffer.len().is_multiple_of(CMP_WORD) {
            let u32_src = self.to_dtype(l, DType::U32)?;
            let out = u32_src.reduce_op(op, &Layout::contiguous(l.shape().clone()), dims)?;
            if op == ReduceOp::ArgMax {
                return Ok(out);
            }
            let flat = Layout::contiguous(out.count);
            return out.to_dtype(&flat, DType::F32)?.to_dtype(&flat, DType::U8);
        }
        let row_op = match op {
            ReduceOp::Sum => RowOp::Sum,
            ReduceOp::Max => RowOp::Max,
            ReduceOp::Min => RowOp::Min,
            ReduceOp::ArgMax => RowOp::ArgMax,
        };
        let rank = l.shape().rank();
        if dims == [rank.saturating_sub(1)]
            && let Some((out, _)) = rows(self, l, None, None, row_op, 0.0)?
        {
            return Ok(out);
        }
        // a non-last dim or a non-contiguous last dim: move it last and copy contiguous, so the rows' results come
        // out in the remaining dims' order
        if let [d] = *dims
            && d < rank
            && (computed(self.dtype) || self.dtype == DType::U32)
            && copyable(self.dtype)
        {
            let order: Vec<usize> = (0..rank).filter(|&i| i != d).chain([d]).collect();
            let (shape, stride) = (l.shape().dims(), l.stride());
            let moved = Layout::new(
                Shape::from(order.iter().map(|&i| shape[i]).collect::<Vec<_>>()),
                order.iter().map(|&i| stride[i]).collect(),
                l.start_offset(),
            );
            let flat = self.contiguous_copy(&moved)?;
            if let Some((out, _)) = rows(
                &flat,
                &Layout::contiguous(moved.shape()),
                None,
                None,
                row_op,
                0.0,
            )? {
                return Ok(out);
            }
        }
        // several dims: one at a time from the last, each result's shape keeping the reduced dim as 1
        if dims.len() > 1 && op != ReduceOp::ArgMax {
            let mut sorted = dims.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            let mut shape = l.shape().dims().to_vec();
            let mut out = self.reduce_op(op, l, &sorted[sorted.len() - 1..])?;
            shape[sorted[sorted.len() - 1]] = 1;
            for &d in sorted[..sorted.len() - 1].iter().rev() {
                out = out.reduce_op(op, &Layout::contiguous(shape.clone()), &[d])?;
                shape[d] = 1;
            }
            return Ok(out);
        }
        // a 16-bit reduction no kernel takes (over another dim) reduces an f32 copy
        if half_of(self.dtype).is_some() {
            let out = self.widened()?.reduce_op(op, l, dims)?;
            if out.dtype == DType::F32 {
                return out.to_dtype(&Layout::contiguous(out.count), self.dtype);
            }
            return Ok(out);
        }
        on_cpu!(self, "reduce_op", |cpu| cpu.reduce_op(op, l, dims))
    }

    fn cmp(&self, op: CmpOp, rhs: &Self, l: &Layout, rhs_l: &Layout) -> Result<Self> {
        let operands = match self.dtype {
            DType::U32 => Some(CmpOperands::U32),
            DType::I64 => Some(CmpOperands::I64),
            DType::F32 => Some(CmpOperands::F32),
            dtype => half_of(dtype).map(CmpOperands::Half),
        };
        if let Some(operands) =
            operands.filter(|_| l.shape().rank() <= MAX_DIMS && rhs.dtype == self.dtype)
        {
            let map_op = match op {
                CmpOp::Eq => MapOp::Eq,
                CmpOp::Ne => MapOp::Ne,
                CmpOp::Lt => MapOp::Lt,
                CmpOp::Le => MapOp::Le,
                CmpOp::Gt => MapOp::Gt,
                CmpOp::Ge => MapOp::Ge,
            };
            let dims = l.shape().dims();
            let count = l.shape().elem_count();
            let out = self.empty(count, DType::U8)?;
            let strides = contiguous_strides(dims);
            let map = Map {
                op: map_op,
                dims,
                a: self.operand(l),
                b: Some(rhs.operand(rhs_l)),
                out: Operand {
                    buffer: &out.buffer,
                    offset: 0,
                    strides: &strides,
                },
                params: [0.0; 2],
            };
            self.device
                .context
                .record(|r| r.cmp(&map, operands))
                .map_err(vk_err)?;
            return Ok(out);
        }
        on_cpu!(self, "cmp", |cpu, rhs| cpu.cmp(op, &rhs, l, rhs_l))
    }

    fn to_dtype(&self, l: &Layout, dtype: DType) -> Result<Self> {
        if dtype == self.dtype && copyable(dtype) {
            return self.contiguous_copy(l);
        }
        let count = l.shape().elem_count();
        if !l.is_contiguous()
            && copyable(self.dtype)
            && can_convert_contiguous(self.dtype, dtype, count)
        {
            return self
                .contiguous_copy(l)?
                .to_dtype(&Layout::contiguous(count), dtype);
        }
        // f16 and f32 convert on the device (a weight kept in f16, widened for a product the matrix cores do not take)
        if l.is_contiguous() {
            let at = (&self.buffer, l.start_offset());
            match (self.dtype, dtype) {
                (DType::U32, DType::F32 | DType::I64) => {
                    let out = self.empty(count, dtype)?;
                    self.device
                        .context
                        .record(|r| r.widen_u32(at, count, &out.buffer, dtype == DType::I64))
                        .map_err(vk_err)?;
                    return Ok(out);
                }
                (DType::U8, DType::F32) if self.buffer.len().is_multiple_of(CMP_WORD) => {
                    let out = self.empty(count, dtype)?;
                    self.device
                        .context
                        .record(|r| r.widen_u8(at, count, &out.buffer))
                        .map_err(vk_err)?;
                    return Ok(out);
                }
                (DType::U8, DType::U32 | DType::I64)
                    if self.buffer.len().is_multiple_of(CMP_WORD) =>
                {
                    let flat = Layout::contiguous(count);
                    return self.to_dtype(l, DType::F32)?.to_dtype(&flat, dtype);
                }
                (DType::F32, DType::U32) => {
                    let out = self.empty(count, dtype)?;
                    self.device
                        .context
                        .record(|r| r.to_u32(at, count, &out.buffer))
                        .map_err(vk_err)?;
                    return Ok(out);
                }
                (DType::I64, DType::U32 | DType::F32) => {
                    let out = self.empty(count, dtype)?;
                    let op = if dtype == DType::U32 {
                        I64Convert::ToU32
                    } else {
                        I64Convert::ToF32
                    };
                    self.device
                        .context
                        .record(|r| r.convert_i64(at, count, &out.buffer, op))
                        .map_err(vk_err)?;
                    return Ok(out);
                }
                (DType::F32, DType::I64) => {
                    let out = self.empty(count, dtype)?;
                    self.device
                        .context
                        .record(|r| r.convert_i64(at, count, &out.buffer, I64Convert::FromF32))
                        .map_err(vk_err)?;
                    return Ok(out);
                }
                (DType::BF16, DType::F16) | (DType::F16, DType::BF16) => {
                    let out = self.empty(count, dtype)?;
                    let to = half_of(dtype).expect("a 16-bit float");
                    self.device
                        .context
                        .record(|r| r.convert_other_half(at, count, &out.buffer, to))
                        .map_err(vk_err)?;
                    return Ok(out);
                }
                (DType::F16, DType::F32) => {
                    let out = self.empty(count, dtype)?;
                    self.device
                        .context
                        .record(|r| r.widen_f16(at, count, &out.buffer))
                        .map_err(vk_err)?;
                    return Ok(out);
                }
                (DType::F32, DType::F16) => {
                    // the kernel writes whole pairs
                    let out = self.empty(count.next_multiple_of(2), dtype)?;
                    let narrowed = self
                        .device
                        .context
                        .record(|r| r.narrow_f16(at, count, &out.buffer))
                        .map_err(vk_err)?;
                    if narrowed {
                        return Ok(VulkanStorage { count, ..out });
                    }
                }
                (DType::F32, DType::U8) => {
                    let out = self.empty(count, dtype)?;
                    self.device
                        .context
                        .record(|r| r.to_u8(at, count, &out.buffer))
                        .map_err(vk_err)?;
                    return Ok(out);
                }
                (DType::F32, DType::F8E4M3) if count.is_multiple_of(E4M3_WORD) => {
                    let out = self.empty(count, dtype)?;
                    self.device
                        .context
                        .record(|r| r.to_e4m3(at, count, &out.buffer))
                        .map_err(vk_err)?;
                    return Ok(out);
                }
                (DType::F8E4M3, DType::F32) if count.is_multiple_of(E4M3_WORD) => {
                    if !at.1.is_multiple_of(E4M3_WORD) {
                        return self
                            .contiguous_copy(l)?
                            .to_dtype(&Layout::contiguous(count), dtype);
                    }
                    let out = self.empty(count, dtype)?;
                    self.device
                        .context
                        .record(|r| r.from_e4m3(at, count, &out.buffer))
                        .map_err(vk_err)?;
                    return Ok(out);
                }
                (DType::BF16 | DType::F16, DType::F8E4M3)
                | (DType::F8E4M3, DType::BF16 | DType::F16)
                    if count.is_multiple_of(E4M3_WORD) =>
                {
                    let flat = Layout::contiguous(count);
                    return self.to_dtype(l, DType::F32)?.to_dtype(&flat, dtype);
                }
                _ => {}
            }
        }
        // a 16-bit float converts on the device through f32
        let (from_half, to_half) = (half_of(self.dtype).is_some(), half_of(dtype).is_some());
        if (from_half || to_half) && l.is_contiguous() {
            let flat = Layout::contiguous(count);
            if from_half {
                let wide = self.convert_half(l.start_offset(), count, DType::F32)?;
                return if dtype == DType::F32 {
                    Ok(wide)
                } else {
                    wide.to_dtype(&flat, dtype)
                };
            }
            if self.dtype == DType::F32 {
                return self.convert_half(l.start_offset(), count, dtype);
            }
            if can_convert_contiguous(self.dtype, DType::F32, count) {
                return self.to_dtype(l, DType::F32)?.convert_half(0, count, dtype);
            }
        }
        on_cpu!(self, "to_dtype", |cpu| cpu.to_dtype(l, dtype))
    }

    fn unary_impl<B: UnaryOpT>(&self, l: &Layout) -> Result<Self> {
        if let Some(op) = unary_op(B::NAME).filter(|_| self.native(l)) {
            return self.map_f32(op, l, None, [0.0; 2]);
        }
        on_cpu!(self, B::NAME, |cpu| cpu.unary_impl::<B>(l))
    }

    fn binary_impl<B: BinaryOpT>(&self, rhs: &Self, l: &Layout, rhs_l: &Layout) -> Result<Self> {
        if let Some(op) = binary_op(B::NAME).filter(|_| self.native(l) && rhs.dtype == self.dtype) {
            return self.map_f32(op, l, Some((rhs, rhs_l)), [0.0; 2]);
        }
        if let Some(op) = binary_op(B::NAME).filter(|&op| {
            op != MapOp::Div
                && self.dtype == DType::U32
                && rhs.dtype == DType::U32
                && l.shape().rank() <= MAX_DIMS
        }) {
            return self.map_u32(op, l, Some((rhs, rhs_l)), [0; 2]);
        }
        if let Some(op) = binary_op(B::NAME).filter(|&op| {
            matches!(
                op,
                MapOp::Add | MapOp::Sub | MapOp::Maximum | MapOp::Minimum
            ) && self.dtype == DType::I64
                && rhs.dtype == DType::I64
                && l.shape().rank() <= MAX_DIMS
        }) {
            return self.map_i64(op, l, rhs, rhs_l);
        }
        on_cpu!(self, B::NAME, |cpu, rhs| cpu
            .binary_impl::<B>(&rhs, l, rhs_l))
    }

    fn where_cond(
        &self,
        l: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        let cond_u8 = self.dtype == DType::U8;
        let cond_ok =
            (cond_u8 && self.buffer.len().is_multiple_of(CMP_WORD)) || self.dtype == DType::U32;
        let value_bytes = t.dtype.size_in_bytes();
        if cond_ok
            && matches!(value_bytes, 2 | 4)
            && f.dtype == t.dtype
            && l.shape().rank() <= MAX_DIMS
        {
            let count = l.shape().elem_count();
            let out = t.empty(count, t.dtype)?;
            let w = Where {
                dims: l.shape().dims(),
                cond: self.operand(l),
                cond_u8,
                t: t.operand(t_l),
                f: f.operand(f_l),
                out: &out.buffer,
            };
            self.device
                .context
                .record(|r| r.where_cond(&w, value_bytes == 2))
                .map_err(vk_err)?;
            return Ok(out);
        }
        on_cpu!(self, "where_cond", |cpu, t, f| cpu
            .where_cond(l, &t, t_l, &f, f_l))
    }

    fn conv1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConv1D,
    ) -> Result<Self> {
        // one row of the 2D convolution, padded along its length alone
        let native = computed(self.dtype)
            && kernel.dtype == self.dtype
            && l.stride().len() == 3
            && kernel_l.is_contiguous();
        if native {
            let p = params;
            let l_out = p.l_out();
            let out = self.empty(p.b_size * p.groups * p.c_out * l_out, self.dtype)?;
            let s = l.stride();
            let half = half_of(self.dtype);
            self.device
                .context
                .record(|r| {
                    let op = inference_vulkan::Conv2d {
                        batch: p.b_size,
                        c_in: p.c_in,
                        c_out: p.c_out,
                        groups: p.groups,
                        i_h: 1,
                        i_w: p.l_in,
                        k_h: 1,
                        k_w: p.k_size,
                        o_h: 1,
                        o_w: l_out,
                        padding: (0, p.padding),
                        stride: p.stride,
                        dilation: p.dilation,
                        x: (&self.buffer, l.start_offset()),
                        x_strides: [s[0], s[1], 0, s[2]],
                        w: (&kernel.buffer, kernel_l.start_offset()),
                        out: &out.buffer,
                    };
                    match half {
                        Some(half) => r.conv2d_half(&op, half),
                        None => r.conv2d_f32(&op),
                    }
                })
                .map_err(vk_err)?;
            return Ok(out);
        }
        on_cpu!(self, "conv1d", |cpu, kernel| cpu
            .conv1d(l, &kernel, kernel_l, params))
    }

    fn conv_transpose1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConvTranspose1D,
    ) -> Result<Self> {
        if let ([s0, s1, s2], [k0, k1, k2]) = (l.stride(), kernel_l.stride()) {
            let p = params;
            let op = |x, w, out| inference_vulkan::ConvTranspose2d {
                batch: p.b_size,
                c_in: p.c_in,
                c_out: p.c_out,
                i_h: 1,
                i_w: p.l_in,
                k_h: 1,
                k_w: p.k_size,
                o_h: 1,
                o_w: p.l_out(),
                stride: p.stride,
                padding: (0, p.padding),
                dilation: p.dilation,
                x,
                x_strides: [*s0, *s1, 0, *s2],
                w,
                w_strides: [*k0, *k1, 0, *k2],
                out,
            };
            if let Some(out) = self.conv_transpose((l, kernel, kernel_l), op) {
                return out;
            }
        }
        on_cpu!(self, "conv_transpose1d", |cpu, kernel| cpu
            .conv_transpose1d(l, &kernel, kernel_l, params))
    }

    fn conv2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConv2D,
    ) -> Result<Self> {
        let native = computed(self.dtype)
            && kernel.dtype == self.dtype
            && l.stride().len() == 4
            && kernel_l.is_contiguous();
        if native {
            let p = params;
            let (o_h, o_w) = (p.out_h(), p.out_w());
            let out = self.empty(p.b_size * p.groups * p.c_out * o_h * o_w, self.dtype)?;
            let s = l.stride();
            let half = half_of(self.dtype);
            self.device
                .context
                .record(|r| {
                    let op = inference_vulkan::Conv2d {
                        batch: p.b_size,
                        c_in: p.c_in,
                        c_out: p.c_out,
                        groups: p.groups,
                        i_h: p.i_h,
                        i_w: p.i_w,
                        k_h: p.k_h,
                        k_w: p.k_w,
                        o_h,
                        o_w,
                        padding: (p.padding, p.padding),
                        stride: p.stride,
                        dilation: p.dilation,
                        x: (&self.buffer, l.start_offset()),
                        x_strides: [s[0], s[1], s[2], s[3]],
                        w: (&kernel.buffer, kernel_l.start_offset()),
                        out: &out.buffer,
                    };
                    match half {
                        Some(half) => r.conv2d_half(&op, half),
                        None => r.conv2d_f32(&op),
                    }
                })
                .map_err(vk_err)?;
            return Ok(out);
        }
        on_cpu!(self, "conv2d", |cpu, kernel| cpu
            .conv2d(l, &kernel, kernel_l, params))
    }

    fn conv_transpose2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConvTranspose2D,
    ) -> Result<Self> {
        if let ([s0, s1, s2, s3], [k0, k1, k2, k3]) = (l.stride(), kernel_l.stride()) {
            let p = params;
            let op = |x, w, out| inference_vulkan::ConvTranspose2d {
                batch: p.b_size,
                c_in: p.c_in,
                c_out: p.c_out,
                i_h: p.i_h,
                i_w: p.i_w,
                k_h: p.k_h,
                k_w: p.k_w,
                o_h: p.out_h(),
                o_w: p.out_w(),
                stride: p.stride,
                padding: (p.padding, p.padding),
                dilation: p.dilation,
                x,
                x_strides: [*s0, *s1, *s2, *s3],
                w,
                w_strides: [*k0, *k1, *k2, *k3],
                out,
            };
            if let Some(out) = self.conv_transpose((l, kernel, kernel_l), op) {
                return out;
            }
        }
        on_cpu!(self, "conv_transpose2d", |cpu, kernel| cpu
            .conv_transpose2d(l, &kernel, kernel_l, params))
    }

    fn avg_pool2d(
        &self,
        l: &Layout,
        kernel: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        if let Some(out) = self.pool2d(l, kernel, stride, inference_vulkan::PoolOp::Avg) {
            return out;
        }
        on_cpu!(self, "avg_pool2d", |cpu| cpu.avg_pool2d(l, kernel, stride))
    }

    fn max_pool2d(
        &self,
        l: &Layout,
        kernel: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        if let Some(out) = self.pool2d(l, kernel, stride, inference_vulkan::PoolOp::Max) {
            return out;
        }
        on_cpu!(self, "max_pool2d", |cpu| cpu.max_pool2d(l, kernel, stride))
    }

    fn upsample_nearest2d(&self, l: &Layout, h: usize, w: usize) -> Result<Self> {
        if let Some(out) = self.upsample2d(l, (h, w), inference_vulkan::UpsampleMode::Nearest) {
            return out;
        }
        on_cpu!(self, "upsample_nearest2d", |cpu| cpu
            .upsample_nearest2d(l, h, w))
    }

    fn upsample_bilinear2d(
        &self,
        l: &Layout,
        h: usize,
        w: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Result<Self> {
        if let [_, _, i_h, i_w] = *l.dims() {
            // PyTorch's CUDA scales, in f32
            let scale = |i: usize, o: usize, factor: Option<f64>| match (align_corners, factor) {
                (true, _) if o > 1 => (i - 1) as f32 / (o - 1) as f32,
                (true, _) => 0.0,
                (false, Some(f)) => (1.0 / f) as f32,
                (false, None) => i as f32 / o as f32,
            };
            let mode = inference_vulkan::UpsampleMode::Bilinear {
                align_corners,
                scale: (scale(i_h, h, scale_h), scale(i_w, w, scale_w)),
            };
            if (i_h, i_w) == (h, w) && computed(self.dtype) {
                return self.contiguous_copy(l);
            }
            if let Some(out) = self.upsample2d(l, (h, w), mode) {
                return out;
            }
        }
        on_cpu!(self, "upsample_bilinear2d", |cpu| cpu.upsample_bilinear2d(
            l,
            h,
            w,
            align_corners,
            scale_h,
            scale_w
        ))
    }

    fn gather(&self, l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        let (src, idx) = (l.shape().dims(), ids_l.shape().dims());
        let same_but_dim =
            src.len() == idx.len() && (0..src.len()).all(|d| d == dim || src[d] == idx[d]);
        if let Some(out) = self
            .select(l, ids, ids_l, dim, true)
            .filter(|_| same_but_dim)
        {
            return out;
        }
        on_cpu!(self, "gather", |cpu, ids| cpu.gather(l, &ids, ids_l, dim))
    }

    fn scatter_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        if let Some(done) = self.scatter_into(
            l,
            (ids, ids_l),
            (src, src_l),
            dim,
            inference_vulkan::ScatterMode::Set,
        ) {
            return done;
        }
        crate::vulkan::note_cpu_fallback("scatter_set", self.dtype);
        let mut cpu = self.cpu()?;
        cpu.scatter_set(l, &ids.cpu()?, ids_l, &src.cpu()?, src_l, dim)?;
        self.replace(&cpu)
    }

    fn scatter_add_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        if let Some(done) = self.scatter_into(
            l,
            (ids, ids_l),
            (src, src_l),
            dim,
            inference_vulkan::ScatterMode::Add,
        ) {
            return done;
        }
        crate::vulkan::note_cpu_fallback("scatter_add_set", self.dtype);
        let mut cpu = self.cpu()?;
        cpu.scatter_add_set(l, &ids.cpu()?, ids_l, &src.cpu()?, src_l, dim)?;
        self.replace(&cpu)
    }

    fn index_select(&self, ids: &Self, l: &Layout, ids_l: &Layout, dim: usize) -> Result<Self> {
        if let Some(out) = self.select(l, ids, ids_l, dim, false) {
            return out;
        }
        on_cpu!(self, "index_select", |cpu, ids| cpu
            .index_select(&ids, l, ids_l, dim))
    }

    fn index_add(
        &self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        if computed(self.dtype) && l.is_contiguous() {
            let flat = Layout::contiguous(l.shape().clone());
            let out = self.contiguous_copy(l)?;
            if let Some(done) = out.scatter_into(
                &flat,
                (ids, ids_l),
                (src, src_l),
                dim,
                inference_vulkan::ScatterMode::IndexAdd,
            ) {
                return done.map(|()| out);
            }
        }
        on_cpu!(self, "index_add", |cpu, ids, src| cpu
            .index_add(l, &ids, ids_l, &src, src_l, dim))
    }

    fn matmul(
        &self,
        rhs: &Self,
        bmnk: (usize, usize, usize, usize),
        l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        let (batch, m, n, k) = bmnk;
        let strides = (batch_stride(l, batch), batch_stride(rhs_l, batch));
        if let (DType::F32, DType::F32, (Some(a_bs), Some(b_bs))) = (self.dtype, rhs.dtype, strides)
        {
            let (a_st, b_st) = (l.stride(), rhs_l.stride());
            let (ar, br) = (a_st.len(), b_st.len());
            let out = self.empty(batch * m * n, DType::F32)?;
            let exact = crate::vulkan::exact_f32_products_active();
            self.device
                .context
                .record(|r| {
                    let op = MatMul {
                        batch,
                        m,
                        n,
                        k,
                        a: MatOperand {
                            buffer: &self.buffer,
                            offset: l.start_offset(),
                            batch_stride: a_bs,
                            row_stride: a_st[ar - 2],
                            col_stride: a_st[ar - 1],
                        },
                        b: MatOperand {
                            buffer: &rhs.buffer,
                            offset: rhs_l.start_offset(),
                            batch_stride: b_bs,
                            row_stride: b_st[br - 2],
                            col_stride: b_st[br - 1],
                        },
                        out: &out.buffer,
                    };
                    if exact {
                        r.matmul_f32_exact(&op)
                    } else {
                        r.matmul_f32(&op)
                    }
                })
                .map_err(vk_err)?;
            return Ok(out);
        }
        if let (Some(half), true, (Some(a_bs), Some(b_bs))) =
            (half_of(self.dtype), rhs.dtype == self.dtype, strides)
        {
            let (a_st, b_st) = (l.stride(), rhs_l.stride());
            let (ar, br) = (a_st.len(), b_st.len());
            let out = self.empty(batch * m * n, self.dtype)?;
            let recorded = self
                .device
                .context
                .record(|r| {
                    let op = MatMul {
                        batch,
                        m,
                        n,
                        k,
                        a: MatOperand {
                            buffer: &self.buffer,
                            offset: l.start_offset(),
                            batch_stride: a_bs,
                            row_stride: a_st[ar - 2],
                            col_stride: a_st[ar - 1],
                        },
                        b: MatOperand {
                            buffer: &rhs.buffer,
                            offset: rhs_l.start_offset(),
                            batch_stride: b_bs,
                            row_stride: b_st[br - 2],
                            col_stride: b_st[br - 1],
                        },
                        out: &out.buffer,
                    };
                    r.matmul_half(&op, half)
                })
                .map_err(vk_err)?;
            if recorded {
                return Ok(out);
            }
        }
        // a 16-bit product the matrix cores do not take (none, or too small for their tiles) runs in f32
        if half_of(self.dtype).is_some() && rhs.dtype == self.dtype {
            let product = self.widened()?.matmul(&rhs.widened()?, bmnk, l, rhs_l)?;
            return product.to_dtype(&Layout::contiguous(batch * m * n), self.dtype);
        }
        on_cpu!(self, "matmul", |cpu, rhs| cpu.matmul(&rhs, bmnk, l, rhs_l))
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_l: &Layout) -> Result<()> {
        if copyable(self.dtype) && dst.dtype == self.dtype {
            return self.copy_words(
                src_l,
                dst,
                dst_offset,
                &contiguous_strides(src_l.shape().dims()),
            );
        }
        crate::vulkan::note_cpu_fallback("copy_strided_src", self.dtype);
        let mut out = dst.cpu()?;
        self.cpu()?.copy_strided_src(&mut out, dst_offset, src_l)?;
        dst.replace(&out)
    }

    fn copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_stride1: usize,
        dst_stride1: usize,
        src_offset: usize,
        dst_offset: usize,
    ) -> Result<()> {
        if copyable(self.dtype) && dst.dtype == self.dtype {
            let src_l = Layout::new(Shape::from((d1, d2)), vec![src_stride1, 1], src_offset);
            return self.copy_words(&src_l, dst, dst_offset, &[dst_stride1, 1]);
        }
        crate::vulkan::note_cpu_fallback("copy2d", self.dtype);
        let mut out = dst.cpu()?;
        self.cpu()?.copy2d(
            &mut out,
            d1,
            d2,
            src_stride1,
            dst_stride1,
            src_offset,
            dst_offset,
        )?;
        dst.replace(&out)
    }

    fn const_set(&mut self, v: crate::scalar::Scalar, l: &Layout) -> Result<()> {
        use crate::scalar::Scalar;
        let fill_bits: Option<(usize, u64)> = match v {
            Scalar::U8(v) => Some((1, u64::from(v))),
            Scalar::F8E4M3(v) => Some((1, u64::from(v.to_bits()))),
            Scalar::BF16(v) => Some((2, u64::from(v.to_bits()))),
            Scalar::F16(v) => Some((2, u64::from(v.to_bits()))),
            Scalar::I16(v) => Some((2, u64::from(v as u16))),
            Scalar::F32(v) => Some((4, u64::from(v.to_bits()))),
            Scalar::U32(v) => Some((4, u64::from(v))),
            Scalar::I32(v) => Some((4, u64::from(v as u32))),
            Scalar::I64(v) => Some((8, v as u64)),
            Scalar::F64(v) => Some((8, v.to_bits())),
        };
        if let Some((size, bits)) = fill_bits.filter(|&(sz, _)| sz == self.dtype.size_in_bytes()) {
            if l.shape().elem_count() == 0 {
                return Ok(());
            }
            let (dims, strides, _) = coalesce_copy_dims(l.shape().dims(), l.stride(), l.stride());
            let split = dims.len().saturating_sub(MAX_DIMS);
            let outer_dims = &dims[..split];
            let inner_dims = &dims[split..];
            let inner_strides = &strides[split..];
            let outer_count: usize = outer_dims.iter().product();
            let contig_dst = is_contiguous_strides(inner_dims, inner_strides);
            return self
                .device
                .context
                .record(|r| {
                    for outer_idx in 0..outer_count {
                        let mut rest = outer_idx;
                        let mut off = l.start_offset();
                        for d in (0..split).rev() {
                            let c = rest % outer_dims[d];
                            rest /= outer_dims[d];
                            off += c * strides[d];
                        }
                        match size {
                            1 => {
                                let out = Operand {
                                    buffer: &self.buffer,
                                    offset: off,
                                    strides: inner_strides,
                                };
                                let map = Map {
                                    op: MapOp::Fill,
                                    dims: inner_dims,
                                    a: out,
                                    b: None,
                                    out,
                                    params: [0.0; 2],
                                };
                                r.copy_b8(
                                    &map,
                                    bits as u8,
                                    contig_dst && off.is_multiple_of(CMP_WORD),
                                )?;
                            }
                            2 | 4 => {
                                let out = Operand {
                                    buffer: &self.buffer,
                                    offset: off,
                                    strides: inner_strides,
                                };
                                let map = Map {
                                    op: MapOp::Fill,
                                    dims: inner_dims,
                                    a: out,
                                    b: None,
                                    out,
                                    params: [0.0; 2],
                                };
                                if size == 4 {
                                    r.copy_b32(&map, bits as u32)?;
                                } else {
                                    r.copy_b16(&map, bits as u16)?;
                                }
                            }
                            8 => {
                                let s2: Vec<usize> = inner_strides.iter().map(|s| s * 2).collect();
                                for (word_off, word) in
                                    [(off * 2, bits as u32), (off * 2 + 1, (bits >> 32) as u32)]
                                {
                                    let out = Operand {
                                        buffer: &self.buffer,
                                        offset: word_off,
                                        strides: &s2,
                                    };
                                    let map = Map {
                                        op: MapOp::Fill,
                                        dims: inner_dims,
                                        a: out,
                                        b: None,
                                        out,
                                        params: [0.0; 2],
                                    };
                                    r.copy_b32(&map, word)?;
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                    Ok(())
                })
                .map_err(vk_err);
        }
        crate::vulkan::note_cpu_fallback("const_set", self.dtype);
        let mut cpu = self.cpu()?;
        cpu.const_set(v, l)?;
        self.replace(&cpu)
    }
}

impl BackendDevice for VulkanDevice {
    type Storage = VulkanStorage;

    fn new(ordinal: usize) -> Result<Self> {
        // an ordinal the machine has none for is refused before anything opens, so it costs the process no device
        if OPENED.get().is_none() {
            let count = inference_vulkan::devices().map_or(0, |devices| devices.len());
            if count > 0 && ordinal >= count {
                crate::bail!(
                    "no Vulkan device {ordinal}: this machine has {count} (vulkan:0 to vulkan:{})",
                    count - 1
                );
            }
        }
        let opened = *OPENED.get_or_init(|| ordinal);
        if opened != ordinal {
            crate::bail!(
                "the Vulkan backend drives one device a process: vulkan:{opened} is open, not vulkan:{ordinal}"
            );
        }
        let context = CONTEXT
            .get_or_init(|| {
                let set = |name| std::env::var_os(name).is_some();
                let mode = if set(crate::vulkan::NO_MATRIX_CORES_ENV) {
                    MatrixCores::Off
                } else if set(crate::vulkan::IGPU_MATRIX_CORES_ENV) {
                    MatrixCores::Any
                } else {
                    MatrixCores::Default
                };
                let context = Context::open(opened, mode).map_err(|err| err.to_string())?;
                // keeps the guard's object, and with it the constructor, in the link
                #[cfg(all(target_os = "linux", target_env = "gnu"))]
                std::hint::black_box(&exit_guard::ARM);
                #[cfg(unix)]
                // SAFETY: the handler only reads the initialized static
                unsafe {
                    libc::atexit(shut_down_at_exit);
                }
                Ok(context)
            })
            .clone()
            .map_err(crate::Error::msg)?;
        Ok(Self {
            context,
            seed: Arc::new(Mutex::new(0)),
        })
    }

    fn location(&self) -> DeviceLocation {
        DeviceLocation::Vulkan {
            gpu_id: OPENED.get().copied().unwrap_or(0),
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        Arc::ptr_eq(&self.context, &rhs.context)
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let count = shape.elem_count();
        let mut buffer = self.buffer(count * dtype.size_in_bytes())?;
        buffer.fill(0).map_err(vk_err)?;
        Ok(VulkanStorage {
            buffer: Arc::new(buffer),
            device: self.clone(),
            count,
            dtype,
        })
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let count = shape.elem_count();
        Ok(VulkanStorage {
            buffer: Arc::new(self.buffer(count * dtype.size_in_bytes())?),
            device: self.clone(),
            count,
            dtype,
        })
    }

    fn storage_from_slice<T: WithDType>(&self, values: &[T]) -> Result<Self::Storage> {
        self.storage_from_bytes(bytes_of(values), values.len(), T::DTYPE)
    }

    fn storage_from_cpu_storage(&self, storage: &CpuStorage) -> Result<Self::Storage> {
        let dtype = storage.dtype();
        cpu_bytes!(storage, |values| self.storage_from_bytes(
            bytes_of(values),
            values.len(),
            dtype
        ))
    }

    fn storage_from_cpu_storage_owned(&self, storage: CpuStorage) -> Result<Self::Storage> {
        self.storage_from_cpu_storage(&storage)
    }

    fn rand_uniform(&self, shape: &Shape, dtype: DType, lo: f64, hi: f64) -> Result<Self::Storage> {
        self.storage_from_cpu_storage(
            &crate::cpu_backend::CpuDevice.rand_uniform(shape, dtype, lo, hi)?,
        )
    }

    fn rand_normal(
        &self,
        shape: &Shape,
        dtype: DType,
        mean: f64,
        std: f64,
    ) -> Result<Self::Storage> {
        self.storage_from_cpu_storage(
            &crate::cpu_backend::CpuDevice.rand_normal(shape, dtype, mean, std)?,
        )
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        *self.seed.lock().expect("vulkan seed poisoned") = seed;
        crate::cpu_backend::CpuDevice.set_seed(seed)
    }

    fn get_current_seed(&self) -> Result<u64> {
        Ok(*self.seed.lock().expect("vulkan seed poisoned"))
    }

    fn synchronize(&self) -> Result<()> {
        self.context.synchronize().map_err(vk_err)
    }
}

#[cfg(test)]
mod tests {
    use inference_vulkan::BlockType;

    use crate::{DType, Device, IndexOp, Result, Tensor};

    fn device() -> Option<Device> {
        match Device::new_vulkan(0) {
            Ok(device) => Some(device),
            Err(err) => {
                eprintln!("skipping: {err}");
                None
            }
        }
    }

    // the GPU's exp, tanh and the like round differently from the CPU's
    const TOLERANCE: f32 = 1e-5;
    // erf GELU from -10 to 10 in steps of 0.01: both tails and the bend between
    const GELU_ERF_STEPS: f32 = 1000.;
    const GELU_ERF_STEP: f64 = 0.01;
    // a bf16 result against the f32 one: a bf16 rounding (2^-8 relative) and a little more for the sums' order
    const BF16_TOLERANCE: f32 = 8e-3;
    // a 2688-term dot product summed in another order
    const DOT_TOLERANCE: f32 = 1e-3;
    // a value one bf16 rounding (half its 2^-8 step) plus f32 sums apart, relative
    const BF16_ROUNDING: f32 = 1.0 / 128.0;
    // attention with f16 queries, keys, values and probabilities (f32 sums): unit-variance inputs land within ~1.5e-3
    const F16_ATTENTION_TOLERANCE: f32 = 4e-3;
    // a 2688-term dot product over activations rounded to int8 blocks, against the outputs' RMS: unit-normal weights
    // and activations leave ~0.6 % (one deviation), and the worst of the expert test's ~28k outputs reaches ~3.1 %
    const INT8_DOT_TOLERANCE: f32 = 5e-2;
    // f16 weights against f32 ones where the f32 kernel does not round them (a few rows): f16's 2^-11, summed
    const HALF_WEIGHT_TOLERANCE: f32 = 2e-3;

    fn assert_same(got: &Tensor, want: &Tensor) -> Result<()> {
        assert_close(got, want, TOLERANCE)
    }

    // within int8 activations' rounding, measured against the outputs' RMS (an output near zero keeps the same
    // absolute error)
    fn assert_int8_close(got: &Tensor, want: &Tensor) -> Result<()> {
        assert_eq!(got.dims(), want.dims());
        let (got, want) = (
            got.flatten_all()?.to_vec1::<f32>()?,
            want.flatten_all()?.to_vec1::<f32>()?,
        );
        let rms = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= INT8_DOT_TOLERANCE * rms,
                "{i}: {g} vs {w} (rms {rms})"
            );
        }
        Ok(())
    }

    fn assert_close(got: &Tensor, want: &Tensor, tolerance: f32) -> Result<()> {
        assert_eq!(got.dims(), want.dims());
        assert!(got.device().is_vulkan());
        let (got, want) = (
            got.flatten_all()?.to_vec1::<f32>()?,
            want.flatten_all()?.to_vec1::<f32>()?,
        );
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= tolerance * w.abs().max(1.0),
                "{i}: {g} vs {w}"
            );
        }
        Ok(())
    }

    // each test process builds every pipeline, so these share one
    crate::gpu_cases!(
        vulkan_cases,
        [
            vulkan_elementwise_ops_match_the_cpu,
            vulkan_qsa_scores_match_the_gathered_sums,
            vulkan_tensors_compute_as_the_cpu_does,
            vulkan_half_conversions_match_the_cpu,
            vulkan_e4m3_conversions_match_the_cpu,
            a_half_weight_linear_matches_its_f32_layer,
            vulkan_quantized_matmuls_match_the_dequantized_weight,
            vulkan_weight_encoders_write_the_cpu_bytes,
            vulkan_expert_matvecs_match_the_dequantized_experts,
            vulkan_moe_combine_sums_each_rows_routes,
            vulkan_short_row_q6_k_matvec_matches_the_dequantized_rows,
            vulkan_clamps_to_scalar_bounds,
            vulkan_copies_rows_to_indexed_slots,
            vulkan_widens_u32_to_f32,
            vulkan_long_row_reductions_match_the_cpu,
            vulkan_write_from_host_lands_each_tensor,
            vulkan_read_u32_later_returns_the_values_as_recorded,
            vulkan_exact_q8_0_matvec_keeps_f32_activations,
            vulkan_hyper_ops_match_their_formulas,
            vulkan_hyper_inject_norm_matches_its_ops,
            vulkan_writes_head_major_rows,
            vulkan_expert_matvecs_skip_routes,
            vulkan_split_expert_matvecs_read_both_stacks,
            vulkan_tiled_matmuls_match_the_cpu,
            vulkan_exact_matmuls_match_the_cpu,
            vulkan_half_index_select_matches_the_cpu,
            vulkan_row_ops_selection_and_matmuls_match_the_cpu,
            vulkan_arg_sort_matches_the_cpu,
            vulkan_spatial_ops_match_the_cpu,
            a_vulkan_scan_step_advances_its_pool_rows,
            a_vulkan_tensor_takes_in_place_writes,
            vulkan_conv2d_matches_the_cpu,
            vulkan_half_ops_match_the_cpu,
            relative_position_attention_matches_its_definition,
            vulkan_dot_matmul_rows_match_their_one_row_products,
            vulkan_matmul_matches_the_cpu_at_odd_widths,
            vulkan_matmul_reads_each_batch_of_a_single_head,
            fused_vulkan_attention_matches_its_definition,
            paged_prefill_in_pieces_matches_one_call,
            paged_prefill_head_major_matches_row_major,
            flash_prompt_cm2_matches_cpu_across_heads_and_modes,
            a_fused_relu_sqr_matches_relu_then_sqr,
            a_fused_gated_rmsnorm_matches_its_composite,
            ranked_top_k_matches_a_sort,
            vulkan_mask_to_box_matches_cpu,
            vulkan_ms_deform_attn_matches_cpu,
            non_contiguous_last_dim_reduce_stays_on_vulkan,
            a_chunked_vulkan_scan_matches_its_steps,
            vulkan_mamba1_scan_matches_cpu,
            biased_decode_matches_its_reference,
            byte_copy_fill_and_9d_permute_stay_on_vulkan,
            i64_ops_casts_and_select_stay_on_vulkan,
            u32_u8_reduce_and_nonzero_stay_on_vulkan,
        ]
    );

    // the native maps: broadcast binary ops, unary ops on strided views, affine, and fills and copies into views
    fn vulkan_elementwise_ops_match_the_cpu() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let a = ((Tensor::arange(0f32, 24., &Device::Cpu)?.reshape((2, 3, 4))? - 11.5)? / 7.)?;
        let row = Tensor::new(&[0.5f32, -2., 3., 1.5], &Device::Cpu)?;
        let (va, vrow) = (a.to_device(&vk)?, row.to_device(&vk)?);
        assert_same(&va.broadcast_mul(&vrow)?, &a.broadcast_mul(&row)?)?;
        assert_same(
            &va.broadcast_sub(&vrow)?.maximum(&va)?,
            &a.broadcast_sub(&row)?.maximum(&a)?,
        )?;
        let view = |t: &Tensor| t.transpose(0, 2).and_then(|t| t.narrow(1, 1, 2));
        assert_same(&view(&va)?.exp()?, &view(&a)?.exp()?)?;
        assert_same(&view(&va)?.silu()?, &view(&a)?.silu()?)?;
        assert_same(&view(&va)?.tanh()?, &view(&a)?.tanh()?)?;
        assert_same(&view(&va)?.relu()?, &view(&a)?.relu()?)?;
        // negative bases under integer exponents, which GLSL's pow leaves undefined
        for e in [2.0, 3.0, 0.0] {
            assert_same(&view(&va)?.powf(e)?, &view(&a)?.powf(e)?)?;
        }
        assert_same(&va.abs()?.powf(0.5)?, &a.abs()?.powf(0.5)?)?;
        let wide = Tensor::arange(-GELU_ERF_STEPS, GELU_ERF_STEPS, &Device::Cpu)?
            .affine(GELU_ERF_STEP, 0.)?;
        assert_same(&wide.to_device(&vk)?.gelu_erf()?, &wide.gelu_erf()?)?;
        assert_same(&((view(&va)? * 3.)? + 0.25)?, &((view(&a)? * 3.)? + 0.25)?)?;
        let vz = Tensor::zeros((4, 6), DType::F32, &vk)?;
        let z = Tensor::zeros((4, 6), DType::F32, &Device::Cpu)?;
        vz.slice_set(&va.reshape((4, 6))?.narrow(1, 0, 3)?.contiguous()?, 1, 2)?;
        z.slice_set(&a.reshape((4, 6))?.narrow(1, 0, 3)?.contiguous()?, 1, 2)?;
        assert_same(&vz, &z)?;
        let ids = Tensor::new(&[3u32, 1, 4], &Device::Cpu)?;
        assert_eq!(
            ids.to_device(&vk)?.contiguous()?.to_vec1::<u32>()?,
            ids.to_vec1::<u32>()?
        );
        Ok(())
    }

    // QSA's indexer scores read in place against the gathered tensor-op form: both 16-bit key types, a key cache
    // viewed past its start, two query rows a sequence
    fn vulkan_qsa_scores_match_the_gathered_sums() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let (seqs, rows_per_seq, heads, d, split, cells, pools) = (3, 2, 4, 128, 64, 40, 24);
        let wave = |n: usize, k: f64| -> Result<Tensor> {
            Tensor::arange(0u32, n as u32, &Device::Cpu)?
                .to_dtype(DType::F32)?
                .affine(k, 0.3)?
                .sin()
        };
        let q = wave(seqs * rows_per_seq * heads * d, 0.37)?.reshape((
            seqs * rows_per_seq,
            heads,
            d,
        ))?;
        let picks = (0..seqs * pools)
            .map(|i| ((i * 7 + 3) % cells) as u32)
            .collect::<Vec<_>>();
        let pool_cells = Tensor::from_vec(picks, (seqs, pools), &Device::Cpu)?;
        let scale = 0.088f32;
        for dtype in [DType::F16, DType::BF16] {
            // four rows ahead of the keys, so the views start past the buffers' first element
            let lo = wave((cells + 4) * split, 0.11)?
                .to_dtype(dtype)?
                .reshape((cells + 4, split))?;
            let hi = wave((cells + 4) * (d - split), 0.23)?
                .to_dtype(dtype)?
                .reshape((cells + 4, d - split))?;
            let (lo, hi) = (lo.narrow(0, 4, cells)?, hi.narrow(0, 4, cells)?);
            let keys = Tensor::cat(&[&lo, &hi], 1)?
                .index_select(&pool_cells.flatten_all()?, 0)?
                .to_dtype(DType::F32)?
                .reshape((seqs, pools, d))?
                .transpose(1, 2)?
                .contiguous()?;
            let want = (q
                .reshape((seqs, rows_per_seq * heads, d))?
                .matmul(&keys)?
                .relu()?
                .reshape((seqs, rows_per_seq, heads, pools))?
                .sum(2)?
                * f64::from(scale))?
            .reshape((seqs * rows_per_seq, pools))?;
            let (vlo, vhi) = (
                lo.to_device(&vk)?.narrow(0, 0, cells)?,
                hi.to_device(&vk)?.narrow(0, 0, cells)?,
            );
            let vlo = Tensor::cat(&[&Tensor::zeros((4, split), dtype, &vk)?, &vlo], 0)?
                .narrow(0, 4, cells)?;
            let vhi = Tensor::cat(&[&Tensor::zeros((4, d - split), dtype, &vk)?, &vhi], 0)?
                .narrow(0, 4, cells)?;
            let got = super::qsa_scores(
                &q.to_device(&vk)?,
                (&vlo, &vhi),
                &pool_cells.to_device(&vk)?,
                rows_per_seq,
                scale,
            )?
            .expect("the kernel takes these operands");
            assert_close(&got, &want, DOT_TOLERANCE)?;
        }
        Ok(())
    }

    fn vulkan_tensors_compute_as_the_cpu_does() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let a = Tensor::arange(0f32, 24., &Device::Cpu)?.reshape((4, 6))?;
        let b = (Tensor::arange(0f32, 24., &Device::Cpu)?.reshape((6, 4))? * 0.5)?;
        let (va, vb) = (a.to_device(&vk)?, b.to_device(&vk)?);
        assert_same(&va, &a)?;
        assert_same(&(&va + &va)?, &(&a + &a)?)?;
        assert_same(&va.matmul(&vb)?, &a.matmul(&b)?)?;
        assert_same(&va.t()?.contiguous()?, &a.t()?.contiguous()?)?;
        assert_same(
            &va.i((.., 1..3))?.contiguous()?,
            &a.i((.., 1..3))?.contiguous()?,
        )?;
        assert_same(
            &crate::nn::ops::softmax_last_dim(&va)?,
            &crate::nn::ops::softmax_last_dim(&a)?,
        )?;
        assert_same(&va.sum_keepdim(1)?, &a.sum_keepdim(1)?)?;
        assert_eq!(
            va.to_dtype(DType::BF16)?
                .to_dtype(DType::F32)?
                .to_vec2::<f32>()?,
            a.to_vec2::<f32>()?
        );
        Ok(())
    }

    // f16, bf16 and f32 convert on the device as the CPU converts them: an odd count, and from a slice's offset
    fn vulkan_half_conversions_match_the_cpu() -> Result<()> {
        use crate::IndexOp;
        let Some(vk) = device() else { return Ok(()) };
        let x = (Tensor::randn(0f32, 3., 1003, &Device::Cpu)? * 7.)?;
        let xv = x.to_device(&vk)?;
        for (cpu, gpu) in [(x.clone(), xv.clone()), (x.i(2..)?, xv.i(2..)?)] {
            let want = cpu.to_dtype(DType::F16)?;
            let half = gpu.to_dtype(DType::F16)?;
            assert_eq!(half.dims(), want.dims());
            assert_eq!(half.to_vec1::<half::f16>()?, want.to_vec1::<half::f16>()?);
            let wide = half.to_dtype(DType::F32)?;
            assert_eq!(
                wide.to_vec1::<f32>()?,
                want.to_dtype(DType::F32)?.to_vec1::<f32>()?
            );
            // between the 16-bit floats directly, rounding as through f32
            let (bf16, want_bf16) = (gpu.to_dtype(DType::BF16)?, cpu.to_dtype(DType::BF16)?);
            assert_eq!(
                bf16.to_dtype(DType::F16)?.to_vec1::<half::f16>()?,
                want_bf16.to_dtype(DType::F16)?.to_vec1::<half::f16>()?
            );
            assert_eq!(
                half.i(1..)?
                    .to_dtype(DType::BF16)?
                    .to_vec1::<half::bf16>()?,
                want.i(1..)?
                    .to_dtype(DType::BF16)?
                    .to_vec1::<half::bf16>()?
            );
        }
        Ok(())
    }

    // E4M3 bytes from f32, bf16 and f16 are the CPU's (subnormals, ties to even, saturation), and widen back as the CPU
    fn vulkan_e4m3_conversions_match_the_cpu() -> Result<()> {
        use float8::F8E4M3;
        let Some(vk) = device() else { return Ok(()) };
        let normal = (Tensor::randn(0f32, 1., 1000, &Device::Cpu)? * 150.)?;
        let tiny = (Tensor::randn(0f32, 1., 1000, &Device::Cpu)? * 0.004)?;
        // ties between neighbors either way, the saturation edge, a value under half the smallest subnormal
        let edges = Tensor::new(
            &[
                0f32,
                -0.0,
                1.0625,
                1.1875,
                448.,
                464.,
                464.5,
                -500.,
                0.0009765625,
                0.0009,
                0.0029296875,
                3e-5,
            ],
            &Device::Cpu,
        )?;
        let x = Tensor::cat(&[&normal, &tiny, &edges], 0)?;
        let bits = |t: &Tensor| -> Result<Vec<u8>> {
            Ok(t.to_vec1::<F8E4M3>()?
                .into_iter()
                .map(|v| v.to_bits())
                .collect())
        };
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let cpu = x.to_dtype(dtype)?;
            let want = cpu.to_dtype(DType::F8E4M3)?;
            let got = cpu.to_device(&vk)?.to_dtype(DType::F8E4M3)?;
            assert_eq!(bits(&got)?, bits(&want)?, "{dtype:?}");
            assert_eq!(
                got.to_dtype(dtype)?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?,
                want.to_dtype(dtype)?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?,
                "{dtype:?} widened"
            );
        }
        Ok(())
    }

    // a linear layer's weight kept in f16 on matrix cores (`Linear::to_half`) gives the f32 layer's products there: a
    // prompt's rows on the f16-weight kernel, a few rows through the widened weight; a bias added either way
    fn a_half_weight_linear_matches_its_f32_layer() -> Result<()> {
        use crate::Module;
        use crate::nn::Linear;
        let Some(vk) = device() else { return Ok(()) };
        if !crate::vulkan::has_matrix_cores(&vk) {
            return Ok(());
        }
        // 300 x 1000 x 384: partial tiles both ways
        let w = Tensor::randn(0f32, 0.05, (1000, 384), &Device::Cpu)?.to_device(&vk)?;
        let b = Tensor::randn(0f32, 1., 1000, &Device::Cpu)?.to_device(&vk)?;
        let full = Linear::new(w, Some(b));
        let half = full.to_half()?;
        assert_eq!(half.weight().dtype(), DType::F16);
        for rows in [300usize, 3] {
            let x = Tensor::randn(0f32, 1., (1, rows, 384), &Device::Cpu)?.to_device(&vk)?;
            let (want, got) = (full.forward(&x)?, half.forward(&x)?);
            assert_eq!(got.dims(), want.dims());
            let diff = (got - &want)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            let scale = want.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
            assert!(
                diff <= HALF_WEIGHT_TOLERANCE * scale,
                "{rows} rows: {diff} of {scale}"
            );
        }
        Ok(())
    }

    // Q8_0 and Q5_0 weights on the Vulkan device take a decode step's and a verify step's rows on the GPU, against the
    // dequantized weight in f32
    fn vulkan_quantized_matmuls_match_the_dequantized_weight() -> Result<()> {
        use crate::Module;
        use crate::quantized::{GgmlDType, QMatMul, QTensor};
        let Some(vk) = device() else { return Ok(()) };
        // 2816 columns: whole 256-value blocks for the k-quants, and a block count no thread stride divides evenly
        let w = Tensor::randn(0f32, 1., (97, 2816), &Device::Cpu)?;
        for dtype in [
            GgmlDType::Q8_0,
            GgmlDType::Q8_1,
            GgmlDType::Q5_0,
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_1,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q8K,
        ] {
            let weight = QTensor::quantize(&w.to_device(&vk)?, dtype)?;
            let dense = weight.dequantize(&Device::Cpu)?;
            let matmul = QMatMul::from_qtensor(weight)?;
            // past 8 rows, the prompt matmul, and from 128 the int8 matrix-core one where the device has it
            for rows in [1usize, 3, 8, 70, 200] {
                let x = Tensor::randn(0f32, 1., (1, rows, 2816), &Device::Cpu)?;
                let want = x.broadcast_matmul(&dense.t()?)?;
                assert_int8_close(&matmul.forward(&x.to_device(&vk)?)?, &want)?;
            }
        }
        Ok(())
    }

    // every type the device encodes gives the bytes in-situ quantization's CPU path writes (ik_llama.cpp's rounding): normal
    // and evenly spread values, a zero block, one-signed, flat and faint groups
    fn vulkan_weight_encoders_write_the_cpu_bytes() -> Result<()> {
        use crate::op_matrix::spread;
        use crate::quantized::{GgmlDType, Quantizer, quantize_blocks};
        let Some(vk) = device() else { return Ok(()) };
        const ROWS: usize = 600;
        const COLS: usize = 2816;
        const EVEN_FROM: usize = 400 * COLS;
        // the sum of four even spreads, near enough to normal
        let mut values = vec![0f32; ROWS * COLS];
        for seed in 1..5 {
            let part = spread(ROWS * COLS, seed);
            values.iter_mut().zip(part).for_each(|(v, p)| *v += p);
        }
        values[..COLS / 11].fill(0.0);
        values[COLS..2 * COLS].iter_mut().for_each(|v| *v = v.abs());
        values[2 * COLS..3 * COLS].fill(0.25);
        for group in values[3 * COLS..4 * COLS]
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .step_by(3)
        {
            group.iter_mut().for_each(|v| *v *= 1e-3);
        }
        values[EVEN_FROM..].copy_from_slice(&spread(ROWS * COLS - EVEN_FROM, 5));
        let host = values.clone();
        let w = Tensor::from_vec(values, (ROWS, COLS), &Device::Cpu)?;
        let mut failed = Vec::new();
        for dtype in [
            GgmlDType::Q8_0,
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            let got = super::quantize_to_qtensor(&w.to_device(&vk)?, dtype)?
                .expect("the device encodes the type");
            let got = got.data()?.into_owned();
            let want = quantize_blocks(dtype, &host, None, COLS, Quantizer::IkLlama)?;
            let block = want.len() / (w.elem_count() / dtype.block_size());
            let wrong: Vec<usize> = (0..want.len() / block)
                .filter(|b| got[b * block..][..block] != want[b * block..][..block])
                .collect();
            if let Some(b) = wrong.first() {
                failed.push(format!(
                    "{dtype:?}: {} of {} blocks, first {b}: {:?} for {:?}",
                    wrong.len(),
                    want.len() / block,
                    &got[b * block..][..block],
                    &want[b * block..][..block]
                ));
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
        Ok(())
    }

    // an expert stack's routes, for each block type the kernels take: one token's (a kernel a route), then several
    // tokens sharing experts (the kernel reading each expert once), over a token's input (x_div k) and over each
    // route's own row (x_div 1); bf16 rows give what their f32 values do
    fn vulkan_expert_matvecs_match_the_dequantized_experts() -> Result<()> {
        use crate::quantized::{GgmlDType, QTensor};
        let Some(vk) = device() else { return Ok(()) };
        let (experts, rows, cols, k) = (4usize, 71usize, 256usize, 2usize);
        let w = Tensor::randn(0f32, 1., (experts, rows, cols), &Device::Cpu)?;
        // the last: 18 slots of one expert, more than a leader takes
        // a prompt's 150 routes, past the grouped kernel's, take the tiled matmul over routes sorted by expert, one
        // expert past a tile of them; 400 average past what sends a prompt's experts to the matrix cores
        let prompt: Vec<u32> = (0..150u32)
            .map(|i| if i % 3 == 0 { 2 } else { i * 7 % 4 })
            .collect();
        let long: Vec<u32> = (0..400u32).map(|i| (i * 5 + i / 7) % 4).collect();
        // one expert of 10 routes beside busy ones (the narrowest tiles)
        let uneven: Vec<u32> = (0..140u32)
            .map(|i| if i % 14 == 0 { 3 } else { i % 3 })
            .collect();
        let routes: [&[u32]; 6] = [
            &[3, 1],
            &[2, 0, 0, 2, 1, 2],
            &[1; 18],
            &prompt,
            &long,
            &uneven,
        ];
        for dtype in [
            GgmlDType::Q5_0,
            GgmlDType::Q8_0,
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_1,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            let weight = QTensor::quantize(&w.to_device(&vk)?, dtype)?;
            let dense = weight.dequantize(&Device::Cpu)?;
            for ids in routes {
                let tokens = ids.len() / k;
                let id_t = Tensor::from_slice(ids, (tokens, k), &Device::Cpu)?;
                for x_div in [k, 1] {
                    let x = Tensor::randn(0f32, 1., (ids.len() / x_div, cols), &Device::Cpu)?;
                    let got = weight
                        .vulkan_expert_mat_vec(&x.to_device(&vk)?, &id_t.to_device(&vk)?, x_div)?
                        .expect("the type runs on Vulkan");
                    let mut want = Vec::new();
                    for (slot, &e) in ids.iter().enumerate() {
                        let row = x.narrow(0, slot / x_div, 1)?;
                        want.push(row.matmul(&dense.get(e as usize)?.t()?)?);
                    }
                    assert_int8_close(&got, &Tensor::cat(&want, 0)?)?;
                    let rounded = x.to_dtype(DType::BF16)?;
                    let [wide, narrow] = [rounded.to_dtype(DType::F32)?, rounded].map(|x| {
                        weight
                            .vulkan_expert_mat_vec(
                                &x.to_device(&vk)?,
                                &id_t.to_device(&vk)?,
                                x_div,
                            )?
                            .expect("the type runs on Vulkan")
                            .flatten_all()?
                            .to_vec1::<f32>()
                    });
                    assert_eq!(wide?, narrow?, "{dtype:?} {} routes", ids.len());
                }
            }
        }
        Ok(())
    }

    // a MoE combine's weighted sums of each row's routes against the CPU's, f32 and bf16 out: one decode row and a
    // prompt's rows, a width off the workgroup's
    fn vulkan_moe_combine_sums_each_rows_routes() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        for (rows, k, hidden) in [(1usize, 8usize, 2048usize), (5, 3, 1001)] {
            let ys = Tensor::randn(0f32, 1., (rows * k, hidden), &Device::Cpu)?;
            let w = Tensor::rand(0f32, 1., (rows, k), &Device::Cpu)?;
            let want = w
                .reshape((rows, 1, k))?
                .matmul(&ys.reshape((rows, k, hidden))?)?
                .reshape((rows, hidden))?;
            for dtype in [DType::F32, DType::BF16] {
                let got =
                    crate::vulkan::moe_combine(&ys.to_device(&vk)?, &w.to_device(&vk)?, dtype)?;
                assert_eq!(got.dtype(), dtype);
                let want = want.to_dtype(dtype)?.to_dtype(DType::F32)?;
                let tolerance = if dtype == DType::F32 {
                    DOT_TOLERANCE
                } else {
                    BF16_TOLERANCE
                };
                assert_close(&got.to_dtype(DType::F32)?, &want, tolerance)?;
            }
        }
        Ok(())
    }

    // a Q6_K weight of one block a row (a hyper-connection's 256-wide mix-up) through the short-row matvec: 1003 rows
    // (a partial last workgroup of 8), one activation row and five
    fn vulkan_short_row_q6_k_matvec_matches_the_dequantized_rows() -> Result<()> {
        use crate::Module;
        use crate::quantized::{GgmlDType, QMatMul, QTensor};
        let Some(vk) = device() else { return Ok(()) };
        let w = Tensor::randn(0f32, 1., (1003, 256), &Device::Cpu)?;
        let weight = QTensor::quantize(&w.to_device(&vk)?, GgmlDType::Q6K)?;
        let dense = weight.dequantize(&Device::Cpu)?;
        let matmul = QMatMul::from_qtensor(weight)?;
        for rows in [1usize, 5] {
            let x = Tensor::randn(0f32, 1., (1, rows, 256), &Device::Cpu)?;
            let want = x.broadcast_matmul(&dense.t()?)?;
            assert_int8_close(&matmul.forward(&x.to_device(&vk)?)?, &want)?;
        }
        Ok(())
    }

    // clamps with scalar bounds (an infinite one too) run as map ops on the device, matching the CPU
    fn vulkan_clamps_to_scalar_bounds() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let x = Tensor::randn(0f32, 2., (5, 37), &Device::Cpu)?;
        let on = x.to_device(&vk)?;
        for (lo, hi) in [
            (-0.5, 0.75),
            (1e-6, f64::INFINITY),
            (f64::NEG_INFINITY, 0.0),
        ] {
            assert_eq!(
                on.clamp(lo, hi)?.to_vec2::<f32>()?,
                x.clamp(lo, hi)?.to_vec2::<f32>()?,
                "{lo} {hi}"
            );
        }
        Ok(())
    }

    // rows copied into the slots u32 indices name on the device, in place, f32 and bf16 alike, as slice_set does; bf16
    // rows of an odd count of values (one a slot: neighbours share a word) too
    fn vulkan_copies_rows_to_indexed_slots() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        for (dtype, row) in [
            (DType::F32, (3, 4)),
            (DType::BF16, (3, 4)),
            (DType::BF16, (1, 1)),
            (DType::BF16, (3, 1)),
        ] {
            let dst = Tensor::randn(0f32, 1., (6, row.0, row.1), &Device::Cpu)?.to_dtype(dtype)?;
            let src = Tensor::randn(0f32, 1., (2, row.0, row.1), &Device::Cpu)?.to_dtype(dtype)?;
            let on = dst.to_device(&vk)?;
            crate::vulkan::copy_rows(
                &src.to_device(&vk)?,
                &on,
                &Tensor::new(&[4u32, 1], &Device::Cpu)?.to_device(&vk)?,
            )?;
            let want = dst.copy()?;
            want.slice_set(&src.narrow(0, 0, 1)?, 0, 4)?;
            want.slice_set(&src.narrow(0, 1, 1)?, 0, 1)?;
            assert_eq!(
                on.to_dtype(DType::F32)?.to_vec3::<f32>()?,
                want.to_dtype(DType::F32)?.to_vec3::<f32>()?,
                "{dtype:?} {row:?}"
            );
        }
        Ok(())
    }

    // i64s (cache slots) copy on the device: a replayed copy of a buffer reads what `slice_set` wrote into it after the
    // capture, and a transposed view copies out as on the CPU
    #[test]
    fn vulkan_copies_i64_in_place() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let values: Vec<i64> = (0..24i64).map(|i| i * (1 << 40) - 7).collect();
        let x = Tensor::from_vec(values, (4, 6), &Device::Cpu)?;
        let dst = Tensor::zeros((4, 6), DType::I64, &vk)?;
        let capturing = crate::vulkan::begin_capture(&vk)?;
        let read = dst.copy();
        let capture = capturing.finish()?;
        dst.slice_set(&x.to_device(&vk)?, 0, 0)?;
        crate::vulkan::replay(&capture)?;
        assert_eq!(read?.to_vec2::<i64>()?, x.to_vec2::<i64>()?);
        assert_eq!(
            x.to_device(&vk)?.t()?.contiguous()?.to_vec2::<i64>()?,
            x.t()?.contiguous()?.to_vec2::<i64>()?
        );
        Ok(())
    }

    // the thread's stream runs its work again, and captures again
    #[test]
    fn vulkan_captures_end_with_a_panic_or_an_error() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let ones = Tensor::ones((4, 6), DType::F32, &vk)?;
        let fail = |panics: bool| -> Result<()> {
            let _capturing = crate::vulkan::begin_capture(&vk)?;
            let _ = (&ones + &ones)?;
            assert!(!panics, "inside a capture");
            crate::bail!("inside a capture")
        };
        for panics in [true, false] {
            let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fail(panics)));
            assert!(!matches!(failed, Ok(Ok(()))));
            assert!(!crate::vulkan::is_capturing(&vk));
            let twos = (&ones + &ones)?;
            assert_eq!(twos.to_vec2::<f32>()?, vec![vec![2f32; 6]; 4]);
        }
        let capturing = crate::vulkan::begin_capture(&vk)?;
        let twos = (&ones + &ones)?;
        crate::vulkan::replay(&capturing.finish()?)?;
        assert_eq!(twos.to_vec2::<f32>()?, vec![vec![2f32; 6]; 4]);
        Ok(())
    }

    // u32s (RoPE positions, cache slots) widen to f32 and i64 on the device, a view's offset included, as on the CPU
    fn vulkan_widens_u32_to_f32() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let values: Vec<u32> = (0..1000u32)
            .map(|i| i * 4099)
            .chain([0, u32::MAX >> 8])
            .collect();
        let x = Tensor::new(values.as_slice(), &Device::Cpu)?;
        let on = x.to_device(&vk)?;
        assert_eq!(
            on.to_dtype(DType::F32)?.to_vec1::<f32>()?,
            x.to_dtype(DType::F32)?.to_vec1::<f32>()?
        );
        assert_eq!(
            on.narrow(0, 7, 500)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?,
            x.narrow(0, 7, 500)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?
        );
        assert_eq!(
            on.narrow(0, 7, 500)?
                .to_dtype(DType::I64)?
                .to_vec1::<i64>()?,
            x.narrow(0, 7, 500)?
                .to_dtype(DType::I64)?
                .to_vec1::<i64>()?
        );
        Ok(())
    }

    // reductions of few long rows, split over workgroups, as the CPU gives them: ties to the lowest index across
    // slices, a row shorter than a slice's multiple
    fn vulkan_long_row_reductions_match_the_cpu() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let (rows, cols) = (3usize, 248_320usize);
        let mut values = Tensor::randn(0f32, 1., (rows, cols), &Device::Cpu)?.to_vec2::<f32>()?;
        // each row's extremes repeated in a later slice, and twice within one
        for row in &mut values {
            for &at in &[70_000usize, 5, 200_001, 70_001] {
                row[at] = 9.0;
            }
            for &at in &[123_456usize, 9_000] {
                row[at] = -9.0;
            }
        }
        let x = Tensor::new(values, &Device::Cpu)?;
        let on = x.to_device(&vk)?;
        assert_eq!(
            on.argmax_keepdim(1)?.to_vec2::<u32>()?,
            x.argmax_keepdim(1)?.to_vec2::<u32>()?
        );
        assert_eq!(
            on.max_keepdim(1)?.to_vec2::<f32>()?,
            x.max_keepdim(1)?.to_vec2::<f32>()?
        );
        assert_eq!(
            on.min_keepdim(1)?.to_vec2::<f32>()?,
            x.min_keepdim(1)?.to_vec2::<f32>()?
        );
        assert_close(&on.sum_keepdim(1)?, &x.sum_keepdim(1)?, 1e-3)
    }

    // several host tensors of mixed types written into Vulkan ones (one a view at an offset) in one batch
    #[test]
    fn vulkan_host_gate_holds_work_until_rung() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let gate = std::sync::Arc::new(crate::vulkan::HostGate::new(&vk, 16)?);
        let dst = Tensor::zeros(4, DType::F32, &vk)?;
        let late = Tensor::zeros(4, DType::F32, &vk)?;
        for value in [2.5f32, -1.0] {
            gate.wait_then_copy(&dst)?;
            // recorded after the gate, so it sees the copy
            late.slice_set(&(&dst + 1.0)?, 0, 0)?;
            vk.as_vulkan_device()?
                .context
                .device()
                .flush()
                .map_err(super::vk_err)?;
            let ringer = gate.clone();
            let started = std::time::Instant::now();
            let ring = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(20));
                let bytes: Vec<u8> = [value; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
                ringer.write(&bytes).expect("gate payload");
                ringer.ring().expect("gate ring");
            });
            assert_eq!(late.to_vec1::<f32>()?, [value + 1.0; 4]);
            ring.join().expect("ringer");
            let waited = started.elapsed();
            assert!(
                waited >= std::time::Duration::from_millis(20)
                    && waited < std::time::Duration::from_millis(500),
                "the gated work ran {waited:?} after its wait began"
            );
        }
        Ok(())
    }

    fn vulkan_write_from_host_lands_each_tensor() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let a = Tensor::zeros(5, DType::U32, &vk)?;
        let b = Tensor::zeros(3, DType::I64, &vk)?;
        let whole = Tensor::zeros(8, DType::F32, &vk)?;
        let c = whole.narrow(0, 2, 4)?;
        let ha = Tensor::new(&[7u32, 1, 2, 9, 4], &Device::Cpu)?;
        let hb = Tensor::new(&[-3i64, 1 << 40, 5], &Device::Cpu)?;
        let hc = Tensor::new(&[0.5f32, 1.5, 2.5, 3.5, 9.0, 9.0], &Device::Cpu)?.narrow(0, 0, 4)?;
        crate::vulkan::write_from_host(&[(&a, &ha), (&b, &hb), (&c, &hc)])?;
        assert_eq!(a.to_vec1::<u32>()?, [7, 1, 2, 9, 4]);
        assert_eq!(b.to_vec1::<i64>()?, [-3, 1 << 40, 5]);
        assert_eq!(
            whole.to_vec1::<f32>()?,
            [0., 0., 0.5, 1.5, 2.5, 3.5, 0., 0.]
        );
        Ok(())
    }

    // a read started before more work returns the values as recorded, from a view's offset too
    fn vulkan_read_u32_later_returns_the_values_as_recorded() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let t = Tensor::new(&[3u32, 1, 4, 1, 5, 9], &vk)?;
        let whole = crate::vulkan::read_u32_later(&t)?;
        let view = crate::vulkan::read_u32_later(&t.narrow(0, 2, 3)?)?;
        let a = Tensor::randn(0f32, 1., (512, 512), &vk)?;
        a.matmul(&a)?;
        assert_eq!(view.finish()?, [4, 1, 5]);
        assert_eq!(whole.finish()?, [3, 1, 4, 1, 5, 9]);
        Ok(())
    }

    // the exact Q8_0 matvec against the dequantized weight in f32: a few rows and many, one activation row and eight; bf16
    // activations too (bf16 out, within one rounding of the f32 product over the same values)
    fn vulkan_exact_q8_0_matvec_keeps_f32_activations() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        // long rows a workgroup each; short ones (8 blocks, 1 block) 8 and 32 to a workgroup, summed within a subgroup,
        // 7 and 259 leaving the last part empty
        for (cols, rows_list) in [(8192, [4usize, 256]), (256, [7, 259]), (32, [7, 259])] {
            for (dtype, tolerance) in [(DType::F32, DOT_TOLERANCE), (DType::BF16, BF16_ROUNDING)] {
                exact_cases(&vk, cols, &rows_list, dtype, tolerance)?;
            }
        }
        Ok(())
    }

    fn exact_cases(
        vk: &Device,
        cols: usize,
        rows_list: &[usize],
        dtype: DType,
        tolerance: f32,
    ) -> Result<()> {
        const INJECT_SCALE: f32 = 0.25;
        use crate::quantized::{GgmlDType, QTensor};
        use crate::vulkan::{BlockKind, BlockWeight};
        let vk = vk.clone();
        let activations = |x_rows: usize| -> Result<Tensor> {
            Tensor::randn(0f32, 1., (x_rows, cols), &Device::Cpu)?
                .to_dtype(dtype)?
                .to_dtype(DType::F32)
        };
        let on = |x: &Tensor| x.to_device(&vk)?.to_dtype(dtype);
        let check = |got: &Tensor, want: &Tensor| {
            assert_eq!(got.dtype(), dtype);
            assert_close(&got.to_dtype(DType::F32)?, want, tolerance)
        };
        for &rows in rows_list {
            let w = Tensor::randn(0f32, 1., (rows, cols), &Device::Cpu)?;
            let q = QTensor::quantize(&w, GgmlDType::Q8_0)?;
            let weight = BlockWeight::new(&vk, BlockKind::Q8_0, (1, rows, cols), &q.data()?)?;
            let dense = q.dequantize(&Device::Cpu)?;
            for x_rows in [1usize, 8] {
                let x = activations(x_rows)?;
                let got = weight
                    .mat_vec_exact(&on(&x)?)?
                    .expect("Q8_0 takes the exact matvec");
                check(&got, &x.matmul(&dense.t()?)?)?;
            }
        }
        // a hyper-connection read's pair, 256 and 4 rows over one input in one dispatch: each its own product, the
        // second also as inject weights (2 sigmoid(scale y))
        let weights = [rows_list[1], rows_list[0]].map(|rows| -> Result<_> {
            let q = QTensor::quantize(
                &Tensor::randn(0f32, 1., (rows, cols), &Device::Cpu)?,
                GgmlDType::Q8_0,
            )?;
            let weight = BlockWeight::new(&vk, BlockKind::Q8_0, (1, rows, cols), &q.data()?)?;
            Ok((weight, q.dequantize(&Device::Cpu)?))
        });
        let [first, second] = weights;
        let ((first, first_dense), (second, second_dense)) = (first?, second?);
        for x_rows in [1usize, 8] {
            let x = activations(x_rows)?;
            let (y1, y2) = first
                .mat_vec_exact_pair(&second, None, &on(&x)?)?
                .expect("two Q8_0 weights take the paired matvec");
            check(&y1, &x.matmul(&first_dense.t()?)?)?;
            let want = x.matmul(&second_dense.t()?)?;
            check(&y2, &want)?;
            let (_, weights) = first
                .mat_vec_exact_pair(&second, Some(INJECT_SCALE), &on(&x)?)?
                .expect("two Q8_0 weights take the paired matvec");
            let want = (crate::nn::ops::sigmoid(&(want * f64::from(INJECT_SCALE))?)? * 2.0)?;
            check(&weights, &want)?;
        }
        Ok(())
    }

    // the fused hyper-connection ops against the tensor ops they stand for: 4 streams of 96, 3 rows; in bf16 too,
    // against the f32 ops over the rounded inputs, within one bf16 rounding
    fn vulkan_hyper_ops_match_their_formulas() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        for (dtype, tolerance) in [(DType::F32, DOT_TOLERANCE), (DType::BF16, BF16_ROUNDING)] {
            hyper_ops_match_their_formulas(&vk, dtype, tolerance)?;
        }
        Ok(())
    }

    fn hyper_ops_match_their_formulas(vk: &Device, dtype: DType, tolerance: f32) -> Result<()> {
        use crate::vulkan::{HyperOp, hyper};
        let (rows, streams, hidden) = (3usize, 4usize, 96usize);
        let cpu = Device::Cpu;
        let randn = |mean: f32, shape: &[usize]| -> Result<Tensor> {
            Tensor::randn(mean, 1f32, shape, &cpu)?
                .to_dtype(dtype)?
                .to_dtype(DType::F32)
        };
        let a = randn(0., &[rows, streams * hidden])?;
        let b = randn(0., &[rows, streams * hidden])?;
        let out = randn(0., &[rows, hidden])?;
        let inject = randn(0., &[rows, streams])?;
        let scale = Tensor::randn(1f32, 0.1, streams * hidden, &cpu)?
            .to_dtype(dtype)?
            .to_dtype(DType::F32)?;
        let on = |t: &Tensor| t.to_device(vk)?.to_dtype(dtype);
        let check = |got: Tensor, want: Tensor| {
            assert_eq!(got.dtype(), dtype);
            assert_close(&got.to_dtype(DType::F32)?, &want, tolerance)
        };
        let sigmoid = |t: &Tensor| crate::nn::ops::sigmoid(t);

        let eps = 1e-6f32;
        let grouped = a.reshape((rows, streams, hidden))?;
        let rms = (grouped.sqr()?.mean_keepdim(2)? + f64::from(eps))?.sqrt()?;
        let want = grouped
            .broadcast_div(&rms)?
            .reshape((rows, streams * hidden))?
            .broadcast_mul(&scale)?;
        let op = HyperOp::GroupNorm {
            group: hidden,
            width: streams * hidden,
            eps,
        };
        check(hyper(op, &on(&a)?, &on(&scale)?, &on(&a)?)?, want)?;

        let want = (sigmoid(&a)? * &b)?
            .reshape((rows, streams, hidden))?
            .mean(1)?;
        check(
            hyper(
                HyperOp::Mix { streams, hidden },
                &on(&a)?,
                &on(&b)?,
                &on(&a)?,
            )?,
            want,
        )?;

        let want = crate::nn::ops::silu(&(&a * 0.25)?)?;
        check(
            hyper(
                HyperOp::ScaledSilu { scale: 0.25 },
                &on(&a)?,
                &on(&a)?,
                &on(&a)?,
            )?,
            want,
        )?;

        let want = (sigmoid(&(&a * 0.25)?)? * 2.0)?;
        check(
            hyper(
                HyperOp::InjectWeights { scale: 0.25 },
                &on(&a)?,
                &on(&a)?,
                &on(&a)?,
            )?,
            want,
        )?;

        let injected = out
            .reshape((rows, 1, hidden))?
            .broadcast_mul(&inject.reshape((rows, streams, 1))?)?
            .reshape((rows, streams * hidden))?;
        let want = (&a + injected)?;
        let op = HyperOp::InjectAdd { streams, hidden };
        check(hyper(op, &on(&a)?, &on(&out)?, &on(&inject)?)?, want)?;

        let gate = randn(0., &[rows])?;
        let want = (&out + out.broadcast_mul(&sigmoid(&gate)?.reshape((rows, 1))?)?)?;
        let op = HyperOp::GatedAdd { hidden };
        check(hyper(op, &on(&out)?, &on(&out)?, &on(&gate)?)?, want)
    }

    // the fused write-back and read norm against the two ops it replaces: 96 values a stream (one a thread), and 2,500
    // (several a thread, the last pass partial); f32 and bf16 (the norm over the streams as written)
    fn vulkan_hyper_inject_norm_matches_its_ops() -> Result<()> {
        use crate::vulkan::{HyperOp, hyper, hyper_inject_norm};
        let Some(vk) = device() else { return Ok(()) };
        let cpu = Device::Cpu;
        let eps = 1e-6f32;
        for (dtype, tolerance) in [(DType::F32, DOT_TOLERANCE), (DType::BF16, BF16_ROUNDING)] {
            for (rows, streams, hidden) in [(3usize, 4usize, 96usize), (2, 4, 2500)] {
                let on = |t: Tensor| t.to_device(&vk)?.to_dtype(dtype);
                let streams_in = on(Tensor::randn(0f32, 1., (rows, streams * hidden), &cpu)?)?;
                let out = on(Tensor::randn(0f32, 1., (rows, hidden), &cpu)?)?;
                let inject = on(Tensor::randn(0f32, 1., (rows, streams), &cpu)?)?;
                let scale = on(Tensor::randn(1f32, 0.1, streams * hidden, &cpu)?)?;
                let written = hyper(
                    HyperOp::InjectAdd { streams, hidden },
                    &streams_in,
                    &out,
                    &inject,
                )?;
                let op = HyperOp::GroupNorm {
                    group: hidden,
                    width: streams * hidden,
                    eps,
                };
                let normed = hyper(op, &written, &scale, &written)?;
                let (got_written, got_normed) =
                    hyper_inject_norm(&streams_in, &out, &inject, &scale, eps)?
                        .expect("the shapes fit the fused kernel");
                let wide = |t: &Tensor| t.to_dtype(DType::F32);
                assert_close(&wide(&got_written)?, &wide(&written)?, tolerance)?;
                assert_close(&wide(&got_normed)?, &wide(&normed)?, tolerance)?;
            }
        }
        Ok(())
    }

    // rows written into a head-major float cache (QSA's indexer layers): each token's heads at its slot's cell, a
    // negative slot skipped; f16 and bf16 (f32 rows rounded as the write reads them) and f32
    fn vulkan_writes_head_major_rows() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let (pages, heads, block_size, row, tokens) = (5usize, 2usize, 8usize, 12usize, 6usize);
        let slots = [3i64, 17, -1, 39, 8, 0];
        let rows = Tensor::randn(0f32, 1., (tokens, heads, row), &Device::Cpu)?;
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let cache = Tensor::zeros((pages, heads, block_size, row), dtype, &vk)?;
            let slot_t = Tensor::new(&slots, &vk)?;
            crate::vulkan::paged_cache_write(
                &rows.to_device(&vk)?,
                &rows.to_device(&vk)?,
                &cache,
                &cache,
                &slot_t,
            )?;
            let mut want = vec![0f32; pages * heads * block_size * row];
            let values = rows
                .to_dtype(dtype)?
                .to_dtype(DType::F32)?
                .to_vec3::<f32>()?;
            for (t, &slot) in slots.iter().enumerate() {
                let Ok(slot) = usize::try_from(slot) else {
                    continue;
                };
                for (h, head) in values[t].iter().enumerate() {
                    let at =
                        ((slot / block_size * heads + h) * block_size + slot % block_size) * row;
                    want[at..at + row].copy_from_slice(head);
                }
            }
            let got = cache
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(got, want, "{dtype:?}");
        }
        Ok(())
    }

    // Decode matvec throughput at Qwen4-35B-A3B's shapes, alone: GB/s of weight bytes a call reads (the expert stacks
    // random block bytes, 8 distinct experts a call, rotated so L2 does not hold them). Run by hand:
    // `cargo nextest run -p inference-tensor --features vulkan --run-ignored only vulkan_decode_matvec_bandwidth`
    #[test]
    #[ignore]
    fn vulkan_decode_matvec_bandwidth() -> Result<()> {
        use crate::Module;
        use crate::quantized::{GgmlDType, QMatMul, QTensor};
        use crate::vulkan::{BlockKind, BlockWeight};
        const CALLS: usize = 400;
        const TRIALS: usize = 5;
        const EXPERTS: usize = 128;
        const ROUTED: usize = 8;
        let Some(vk) = device() else { return Ok(()) };
        let time = |label: &str,
                    bytes: usize,
                    mut call: Box<dyn FnMut(usize) -> Result<Tensor> + '_>|
         -> Result<()> {
            for i in 0..CALLS / 10 {
                call(i)?;
            }
            vk.synchronize()?;
            // the best of a few trials: the card's clocks drift between them
            let mut each = f64::MAX;
            for _ in 0..TRIALS {
                let start = std::time::Instant::now();
                for i in 0..CALLS {
                    call(i)?;
                }
                vk.synchronize()?;
                each = each.min(start.elapsed().as_secs_f64() / CALLS as f64);
            }
            println!(
                "{label:40} {:7.1} us  {:6.0} GB/s",
                each * 1e6,
                bytes as f64 / each / 1e9
            );
            Ok(())
        };
        let x = |cols: usize, rows: usize| {
            Tensor::randn(0f32, 1., (rows, cols), &Device::Cpu)?.to_device(&vk)
        };
        for (label, kind, block_bytes, rows, cols) in [
            (
                "moe iq4_xs 1024x2048 (gate+up)",
                BlockKind::Iq4Xs,
                136usize,
                1024usize,
                2048usize,
            ),
            ("moe q4_k 2048x512 (down)", BlockKind::Q4K, 144, 2048, 512),
        ] {
            let per_expert = rows * cols / 256 * block_bytes;
            let mut seed = 0x9e37_79b9_u32;
            let bytes: Vec<u8> = (0..EXPERTS * per_expert)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    // keep f16 scales finite: no all-ones exponent
                    (seed & 0x3f) as u8
                })
                .collect();
            let weight = BlockWeight::new(&vk, kind, (EXPERTS, rows, cols), &bytes)?;
            let xs = x(cols, 1)?;
            let ids: Vec<Tensor> = (0..16)
                .map(|r| {
                    let ids: Vec<u32> = (0..ROUTED)
                        .map(|e| ((r * ROUTED + e) * 37 % EXPERTS) as u32)
                        .collect();
                    Tensor::new(ids.as_slice(), &vk)?.reshape((1, ROUTED))
                })
                .collect::<Result<_>>()?;
            time(
                label,
                ROUTED * per_expert,
                Box::new(|i| weight.expert_mat_vec(&xs, &ids[i % ids.len()], ROUTED)),
            )?;
        }
        for (label, dtype, block_bytes, rows, cols) in [
            (
                "q5_k 8192x2048",
                GgmlDType::Q5K,
                176usize,
                8192usize,
                2048usize,
            ),
            ("q5_k 4096x2048", GgmlDType::Q5K, 176, 4096, 2048),
            ("q8_0 2048x4096 (long)", GgmlDType::Q8_0, 34 * 8, 2048, 4096),
            ("q8_0 2048x512", GgmlDType::Q8_0, 34 * 8, 2048, 512),
        ] {
            let w = Tensor::randn(0f32, 1., (rows, cols), &Device::Cpu)?;
            let matmul = QMatMul::from_qtensor(QTensor::quantize(&w.to_device(&vk)?, dtype)?)?;
            let xs = x(cols, 1)?;
            time(
                label,
                rows * cols / 256 * block_bytes,
                Box::new(|_| matmul.forward(&xs)),
            )?;
        }
        // the hyper-connection read's paired exact Q8_0 matvec (256 + 4 rows of 8192), and the shared expert's GLU
        let q8 = |rows: usize, cols: usize| -> Result<BlockWeight> {
            let w = Tensor::randn(0f32, 1., (rows, cols), &Device::Cpu)?;
            let q = QTensor::quantize(&w, GgmlDType::Q8_0)?;
            BlockWeight::new(&vk, BlockKind::Q8_0, (1, rows, cols), &q.data()?)
        };
        // COPIES of each, rotated so L2 does not hold them: a decode step reads them from memory
        const COPIES: usize = 8;
        let pairs = (0..COPIES)
            .map(|_| Ok((q8(256, 8192)?, q8(4, 8192)?)))
            .collect::<Result<Vec<_>>>()?;
        let xs = x(8192, 1)?;
        time(
            "exact q8_0 256+4 x 8192 (pair)",
            260 * 8192 / 32 * 34,
            Box::new(|i| {
                let (down, inject) = &pairs[i % COPIES];
                Ok(down
                    .mat_vec_exact_pair(inject, Some(0.25), &xs)?
                    .expect("paired")
                    .0)
            }),
        )?;
        let reads = (0..COPIES)
            .map(|_| q8(8192, 256))
            .collect::<Result<Vec<_>>>()?;
        let xs = x(256, 1)?;
        time(
            "exact q8_0 8192 x 256",
            8192 * 256 / 32 * 34,
            Box::new(|i| Ok(reads[i % COPIES].mat_vec_exact(&xs)?.expect("exact"))),
        )?;
        let glus = (0..COPIES)
            .map(|_| Ok((q8(512, 2048)?, q8(512, 2048)?)))
            .collect::<Result<Vec<_>>>()?;
        let xs = x(2048, 1)?;
        time(
            "glu q8_0 2 x 512x2048 (shared expert)",
            2 * 512 * 2048 / 32 * 34,
            Box::new(|i| {
                let (gate, up) = &glus[i % COPIES];
                Ok(gate
                    .glu_mat_vec(
                        up,
                        &xs,
                        crate::vulkan::GluAct::Silu,
                        inference_vulkan::GLU_UNSCALED,
                    )?
                    .expect("glu"))
            }),
        )?;
        // Qwen4's QSA prompt attention: 256 rows against 12,288 cached positions (16 heads over 2, 256 wide, f16
        // cache in vLLM's layout), as TFLOPS of the QK and PV products
        {
            const BLOCK: usize = 32;
            let (rows, context, heads, kv_heads, head) =
                (256usize, 12288usize, 16usize, 2usize, 256usize);
            let blocks = context / BLOCK;
            let kc = Tensor::randn(
                0f32,
                1.,
                (blocks, kv_heads, head / 8, BLOCK, 8),
                &Device::Cpu,
            )?
            .to_dtype(DType::F16)?
            .to_device(&vk)?;
            let vc = Tensor::randn(0f32, 1., (blocks, kv_heads, head, BLOCK), &Device::Cpu)?
                .to_dtype(DType::F16)?
                .to_device(&vk)?;
            let q = Tensor::randn(0f32, 1., (rows, heads, head), &Device::Cpu)?.to_device(&vk)?;
            let table: Vec<u32> = (0..blocks as u32).collect();
            let table = Tensor::new(table.as_slice(), &vk)?;
            let op = crate::vulkan::PagedPrefill {
                q: &q,
                window: None,
                key_cache: &kc,
                value_cache: &vc,
                block_table: &table,
                context,
                scale: 1.0 / (head as f32).sqrt(),
                keep: None,
                sinks: None,
                softcap: None,
                bidirectional: false,
            };
            let flops = 4 * rows * (context - rows / 2) * heads * head;
            let start = std::time::Instant::now();
            const PREFILL_CALLS: usize = 20;
            for _ in 0..PREFILL_CALLS {
                crate::vulkan::paged_prefill(&op)?;
            }
            vk.synchronize()?;
            let each = start.elapsed().as_secs_f64() / PREFILL_CALLS as f64;
            println!(
                "{:40} {:7.1} us  {:6.1} TFLOPS",
                "prefill attention 256 x 12288 (h256)",
                each * 1e6,
                flops as f64 / each / 1e12
            );
        }
        // Qwen4's GDN recurrence (16 key heads over 32 value heads, 128 wide): a 4,096-token prompt chunk and a token
        for seq in [4096usize, 1] {
            let (k_heads, v_heads, head) = (16usize, 32usize, 128usize);
            let conv_dim = 2 * k_heads * head + v_heads * head;
            let mixed =
                Tensor::randn(0f32, 1., (1, seq, conv_dim), &Device::Cpu)?.to_device(&vk)?;
            let gate = || -> Result<Tensor> {
                Tensor::randn(0f32, 1., (1, seq, v_heads), &Device::Cpu)?.to_device(&vk)
            };
            let (b, a) = (gate()?, gate()?);
            let a_log = Tensor::randn(0f32, 0.1, v_heads, &Device::Cpu)?.to_device(&vk)?;
            let dt_bias = Tensor::randn(0f32, 0.1, v_heads, &Device::Cpu)?.to_device(&vk)?;
            let state = Tensor::zeros((1, v_heads, head, head), DType::F32, &vk)?;
            let op = crate::vulkan::GdnRecurrence {
                mixed: &mixed,
                b: &b,
                a: &a,
                a_log: &a_log,
                dt_bias: &dt_bias,
                state: &state,
                k_heads,
                tiled: false,
                eps: 1e-6,
                in_place: false,
            };
            time(
                &format!("gdn recurrence {seq} tokens"),
                0,
                Box::new(|_| Ok(crate::vulkan::gdn_recurrence(&op)?.expect("gdn").0)),
            )?;
        }
        // a decode token's routing (Qwen4: softmax over 256, top 8, renormalized), and a 4-value op as the floor
        let logits = x(256, 1)?;
        let route = crate::vulkan::Route {
            logits: &logits,
            selection_bias: None,
            top_k: 8,
            score_fn: crate::vulkan::RouterFn::Softmax,
            weight_fn: crate::vulkan::RouterFn::Raw,
            renormalize: true,
            norm_min: 0.0,
            output_scale: 1.0,
            clip: None,
        };
        time(
            "router 256 top 8",
            256 * 4,
            Box::new(|_| Ok(crate::vulkan::moe_router(&route)?.0)),
        )?;
        let tiny = x(4, 1)?;
        let op = crate::vulkan::HyperOp::InjectWeights { scale: 0.25 };
        time(
            "hyper 4 values (floor)",
            16,
            Box::new(|_| crate::vulkan::hyper(op, &tiny, &tiny, &tiny)),
        )?;
        Ok(())
    }

    // routes of SKIP_ROUTE among an expert stack's, on the matvec (a decode's few) and the tiled kernels (a prompt's,
    // and past what sends a prompt to the matrix cores): zeros there, the rest as the stack gives them unskipped
    fn vulkan_expert_matvecs_skip_routes() -> Result<()> {
        use crate::quantized::{GgmlDType, QTensor};
        use crate::vulkan::{BlockKind, BlockWeight, SKIP_ROUTE};
        let Some(vk) = device() else { return Ok(()) };
        let (experts, rows, cols, k) = (4usize, 71usize, 256usize, 2usize);
        let w = Tensor::randn(0f32, 1., (experts, rows, cols), &Device::Cpu)?;
        let stack = QTensor::quantize(&w, GgmlDType::Q8_0)?;
        let weight = BlockWeight::new(&vk, BlockKind::Q8_0, (experts, rows, cols), &stack.data()?)?;
        let skipped = |n: u32, every: u32| -> Vec<u32> {
            (0..n)
                .map(|i| {
                    if i % every == 1 {
                        SKIP_ROUTE
                    } else {
                        (i * 7 + i / 5) % 4
                    }
                })
                .collect()
        };
        for ids in [
            vec![SKIP_ROUTE, 1],
            skipped(12, 3),
            skipped(150, 3),
            skipped(400, 4),
        ] {
            let tokens = ids.len() / k;
            for x_div in [k, 1] {
                let x = Tensor::randn(0f32, 1., (ids.len() / x_div, cols), &Device::Cpu)?
                    .to_device(&vk)?;
                let id_t = Tensor::from_slice(&ids, (tokens, k), &Device::Cpu)?.to_device(&vk)?;
                let got = weight.expert_mat_vec_skipping(&x, &id_t, x_div)?;
                // the skipped routes on expert 0, then their rows zeroed
                let kept: Vec<u32> = ids
                    .iter()
                    .map(|&e| if e == SKIP_ROUTE { 0 } else { e })
                    .collect();
                let kept_t =
                    Tensor::from_slice(&kept, (tokens, k), &Device::Cpu)?.to_device(&vk)?;
                let mask: Vec<f32> = ids
                    .iter()
                    .map(|&e| f32::from(u8::from(e != SKIP_ROUTE)))
                    .collect();
                let mask = Tensor::from_slice(&mask, (ids.len(), 1), &Device::Cpu)?;
                let want = weight
                    .expert_mat_vec(&x, &kept_t, x_div)?
                    .to_device(&Device::Cpu)?
                    .broadcast_mul(&mask)?;
                assert_close(&got, &want, DOT_TOLERANCE)?;
            }
        }
        Ok(())
    }

    // one pass over a cached stack and a host stack (an offloaded layer's decode): route ids at or past the cache's
    // expert count read the host stack, matching one stack of both, for every block type (random blocks, as the file
    // stores them: MXFP4 and IQ4_KS convert on upload)
    fn vulkan_split_expert_matvecs_read_both_stacks() -> Result<()> {
        use crate::vulkan::{BlockKind, BlockWeight, SPLIT_MAX_ROUTES};
        let Some(vk) = device() else { return Ok(()) };
        let (cached, hosted, rows, cols, k) = (3usize, 5usize, 71usize, 512usize, 8usize);
        let mut seed = 0x2545_f491_u32;
        for kind in [
            BlockKind::Q8_0,
            BlockKind::Q5_0,
            BlockKind::Q4_0,
            BlockKind::Q4_1,
            BlockKind::Q5_1,
            BlockKind::Q4K,
            BlockKind::Q5K,
            BlockKind::Q6K,
            BlockKind::Iq4Xs,
            BlockKind::Iq3S,
            BlockKind::Q3K,
            BlockKind::Q2K,
            BlockKind::Iq4Nl,
            BlockKind::Mxfp4,
            BlockKind::Iq4Ks,
            BlockKind::Nvfp4,
            BlockKind::Iq2Xxs,
            BlockKind::Iq2Xs,
            BlockKind::Iq2S,
            BlockKind::Iq3Xxs,
            BlockKind::Iq1S,
            BlockKind::Iq1M,
            BlockKind::Iq2K,
            BlockKind::Iq3K,
            BlockKind::Iq4K,
            BlockKind::Iq2Ks,
            BlockKind::Iq3Ks,
            BlockKind::Iq4Kss,
            BlockKind::Iq2Kl,
            BlockKind::Iq1Kt,
            BlockKind::Iq2Kt,
            BlockKind::Iq3Kt,
            BlockKind::Iq4Kt,
            BlockKind::Iq5K,
            BlockKind::Iq6K,
            BlockKind::Iq5Ks,
            BlockKind::Tq1_0,
            BlockKind::Tq2_0,
            BlockKind::Q1_0,
            BlockKind::Q2_0,
            BlockKind::Ptq1_0,
        ] {
            let ty = super::block_type(kind);
            let file_row = super::file_row_bytes(ty, cols);
            let expert_bytes = rows * file_row;
            let mut bytes: Vec<u8> = (0..(cached + hosted) * expert_bytes)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    // keep f16 scales finite: no all-ones exponent
                    (seed & 0x3f) as u8
                })
                .collect();
            // MXFP4's E8M0 scales and the row scales (f32, or f16 at 2 bytes) near 1, where random bytes would make them
            // vanish
            match (ty, ty.row_scale_bytes()) {
                (BlockType::MXFP4, _) => bytes
                    .as_chunks_mut::<{ super::MXFP4_FILE_BLOCK_BYTES }>()
                    .0
                    .iter_mut()
                    .for_each(|b| b[0] = 120 + b[0] % 8),
                (_, 2) => bytes.chunks_exact_mut(file_row).for_each(|row| {
                    row[..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes())
                }),
                (_, 4) => bytes
                    .chunks_exact_mut(file_row)
                    .for_each(|row| row[..4].copy_from_slice(&0.01f32.to_le_bytes())),
                _ => {}
            }
            let (cache_bytes, host_bytes) = bytes.split_at(cached * expert_bytes);
            let cache = BlockWeight::new(&vk, kind, (cached, rows, cols), cache_bytes)?;
            let host = BlockWeight::new_in_host(&vk, kind, (hosted, rows, cols), host_bytes)?;
            let both = BlockWeight::new(&vk, kind, (cached + hosted, rows, cols), &bytes)?;
            // a decode's routes, a verify step's (the most the pass takes), one expert's several times
            let decode: Vec<u32> = (0..k as u32).map(|i| (i * 3 + 1) % 8).collect();
            let verify: Vec<u32> = (0..SPLIT_MAX_ROUTES as u32)
                .map(|i| (i * 5 + i / 9) % 8)
                .collect();
            for ids in [decode, verify, vec![6; k]] {
                let tokens = ids.len() / k;
                let id_t = Tensor::from_slice(&ids, (tokens, k), &Device::Cpu)?.to_device(&vk)?;
                for x_div in [k, 1] {
                    let x = Tensor::randn(0f32, 1., (ids.len() / x_div, cols), &Device::Cpu)?
                        .to_device(&vk)?;
                    let got = cache.expert_mat_vec_split(&host, cached, &x, &id_t, x_div, None)?;
                    let want = both.expert_mat_vec(&x, &id_t, x_div)?;
                    assert_close(&got, &want, DOT_TOLERANCE)
                        .map_err(|err| err.context(format!("{kind:?}, {} routes", ids.len())))?;
                }
            }
        }
        Ok(())
    }

    // the tiled matmul over sizes off its tiles: attention's q k^T (b strided along n) and p v (b unit-stride along n)
    fn vulkan_tiled_matmuls_match_the_cpu() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        // on matrix cores the inputs are rounded to f16, whose products f32 holds exactly: the reference rounds them too
        let cores = vk.as_vulkan_device()?.context.has_matrix_cores();
        let rounded = |t: &Tensor| -> Result<Tensor> {
            if cores {
                t.to_dtype(DType::F16)?.to_dtype(DType::F32)
            } else {
                Ok(t.clone())
            }
        };
        let check = |a: &Tensor, b: &Tensor| -> Result<()> {
            let got = a.to_device(&vk)?.matmul(&b.to_device(&vk)?)?;
            assert_close(&got, &rounded(a)?.matmul(&rounded(b)?)?, DOT_TOLERANCE)
        };
        let q = Tensor::randn(0f32, 1., (3, 70, 40), &Device::Cpu)?;
        let k = Tensor::randn(0f32, 1., (3, 131, 40), &Device::Cpu)?;
        let v = Tensor::randn(0f32, 1., (3, 131, 24), &Device::Cpu)?;
        // b transposed (k its unit stride), then an unaligned k against an n-contiguous b
        check(&q, &k.t()?)?;
        check(&q.matmul(&k.t()?)?, &v)?;
        // enough tiles for the 128 x 128 build on a discrete GPU (smaller products take 64 x 64 there), with edges
        let wide = Tensor::randn(0f32, 1., (1, 2100, 128), &Device::Cpu)?;
        check(
            &wide,
            &Tensor::randn(0f32, 1., (128, 1300), &Device::Cpu)?.unsqueeze(0)?,
        )?;
        // whole 128 x 128 tiles and their edges, against a transposed weight and an n-contiguous b
        let x = Tensor::randn(0f32, 1., (1, 300, 256), &Device::Cpu)?;
        let w = Tensor::randn(0f32, 1., (260, 256), &Device::Cpu)?;
        check(&x, &w.t()?.unsqueeze(0)?)?;
        let y = Tensor::randn(0f32, 1., (2, 64, 200), &Device::Cpu)?;
        check(
            &x.narrow(1, 0, 130)?.narrow(2, 0, 64)?.repeat((2, 1, 1))?,
            &y,
        )?;
        // a strided a (its k not unit): no vector loads
        check(&q.transpose(1, 2)?.contiguous()?.transpose(1, 2)?, &k.t()?)?;
        Ok(())
    }

    // exact f32 products (a router's) against the CPU: split along k where the grid is short, a batch, an odd k, a
    // strided a (no vector loads) and a transposed weight
    fn vulkan_exact_matmuls_match_the_cpu() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let check = |a: &Tensor, b: &Tensor| -> Result<()> {
            let got =
                crate::vulkan::exact_f32_products(|| a.to_device(&vk)?.matmul(&b.to_device(&vk)?))?;
            assert_close(&got, &a.matmul(b)?, DOT_TOLERANCE)
        };
        let x = Tensor::randn(0f32, 1., (1, 70, 2048), &Device::Cpu)?;
        let router = Tensor::randn(0f32, 1., (256, 2048), &Device::Cpu)?;
        check(&x, &router.t()?.unsqueeze(0)?)?;
        check(
            &x.transpose(1, 2)?.contiguous()?.transpose(1, 2)?,
            &router.t()?.unsqueeze(0)?,
        )?;
        let xs = Tensor::randn(0f32, 1., (3, 130, 1031), &Device::Cpu)?;
        let w = Tensor::randn(0f32, 1., (3, 1031, 40), &Device::Cpu)?;
        check(&xs, &w)?;
        check(&xs.narrow(2, 0, 1028)?, &w.narrow(1, 0, 1028)?)?;
        Ok(())
    }

    // f32 matmul throughput at a speech encoder's shapes (Parakeet over 10 minutes: 7500 frames, 1024 wide, a
    // transposed weight), on whichever kernel the device takes
    #[test]
    #[ignore]
    fn f32_matmul_throughput() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        const RUNS: usize = 10;
        for (m, n, k) in [
            (7500, 4096, 1024),
            (7500, 1024, 4096),
            (7500, 1024, 1024),
            (7500, 256, 1024),
            (1024, 256, 1024),
        ] {
            let x = Tensor::randn(0f32, 1., (m, k), &vk)?;
            let w = Tensor::randn(0f32, 1., (n, k), &vk)?;
            x.matmul(&w.t()?)?.sum_all()?.to_scalar::<f32>()?;
            let start = std::time::Instant::now();
            let mut last = None;
            for _ in 0..RUNS {
                last = Some(x.matmul(&w.t()?)?);
            }
            last.expect("runs").sum_all()?.to_scalar::<f32>()?;
            let secs = start.elapsed().as_secs_f64() / RUNS as f64;
            let tflops = 2.0 * (m * n * k) as f64 / secs / 1e12;
            eprintln!("{m} x {n} x {k}: {:.1} ms, {tflops:.2} TFLOPS", secs * 1e3);
        }
        Ok(())
    }

    // row ops, row selection and matmuls on the GPU: RMS norm, softmax, sigmoid, last-dim reductions, embedding and
    // gather lookups, and batched matmuls with a transposed operand
    // f16 and bf16 rows selected on the GPU as words: an even row (a KV cache's blocks), an odd row and a row at an odd
    // offset (the CPU's fallback), against the CPU
    fn vulkan_half_index_select_matches_the_cpu() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let ids = Tensor::new(&[4u32, 0, 4, 2], &Device::Cpu)?;
        for dtype in [DType::F16, DType::BF16] {
            for (shape, offset) in [
                (&[6usize, 3, 8][..], 0usize),
                (&[6, 5][..], 0),
                (&[7, 6][..], 1),
            ] {
                let n: usize = shape.iter().product();
                let x = Tensor::arange(0f32, n as f32, &Device::Cpu)?.to_dtype(dtype)?;
                let x = x.narrow(0, offset, n - offset)?;
                let rows = (n - offset) / shape[1..].iter().product::<usize>();
                let mut dims = shape.to_vec();
                dims[0] = rows;
                let x = x.narrow(0, 0, dims.iter().product())?.reshape(dims)?;
                let want = x.index_select(&ids, 0)?;
                let got = x.to_device(&vk)?.index_select(&ids.to_device(&vk)?, 0)?;
                assert_eq!(
                    got.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                    want.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                    "{dtype:?} {shape:?} at {offset}"
                );
            }
        }
        Ok(())
    }

    fn vulkan_row_ops_selection_and_matmuls_match_the_cpu() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let x = Tensor::randn(0f32, 1., (3, 5, 300), &Device::Cpu)?;
        let alpha = Tensor::randn(1f32, 0.1, 300, &Device::Cpu)?;
        let (vx, valpha) = (x.to_device(&vk)?, alpha.to_device(&vk)?);
        let ops = crate::nn::ops::rms_norm;
        assert_same(&ops(&vx, &valpha, 1e-6)?, &ops(&x, &alpha, 1e-6)?)?;
        // off-centre rows, so the mean matters
        let shifted = (&x * 1.5)?.affine(1., 2.)?;
        let beta = Tensor::randn(0f32, 0.5, 300, &Device::Cpu)?;
        let (vshifted, vbeta) = (shifted.to_device(&vk)?, beta.to_device(&vk)?);
        let norm = crate::nn::ops::layer_norm;
        assert_same(
            &norm(&vshifted, &valpha, &vbeta, 1e-5)?,
            &norm(&shifted, &alpha, &beta, 1e-5)?,
        )?;
        assert_same(
            &crate::nn::ops::softmax_last_dim(&vx)?,
            &crate::nn::ops::softmax_last_dim(&x)?,
        )?;
        assert_same(
            &crate::nn::ops::sigmoid(&vx)?,
            &crate::nn::ops::sigmoid(&x)?,
        )?;
        assert_close(&vx.sum_keepdim(2)?, &x.sum_keepdim(2)?, DOT_TOLERANCE)?;
        assert_same(&vx.max_keepdim(2)?, &x.max_keepdim(2)?)?;
        assert_eq!(
            vx.argmax_keepdim(2)?.to_vec3::<u32>()?,
            x.argmax_keepdim(2)?.to_vec3::<u32>()?
        );
        let table = Tensor::randn(0f32, 1., (50, 16), &Device::Cpu)?;
        let ids = Tensor::new(&[7u32, 0, 49, 7], &Device::Cpu)?;
        let (vtable, vids) = (table.to_device(&vk)?, ids.to_device(&vk)?);
        assert_same(
            &vtable.index_select(&vids, 0)?,
            &table.index_select(&ids, 0)?,
        )?;
        let picks = Tensor::new(&[[3u32, 1], [0, 15]], &Device::Cpu)?;
        let (rows, vrows) = (table.narrow(0, 0, 2)?, vtable.narrow(0, 0, 2)?);
        assert_same(
            &vrows.contiguous()?.gather(&picks.to_device(&vk)?, 1)?,
            &rows.contiguous()?.gather(&picks, 1)?,
        )?;
        let a = Tensor::randn(0f32, 1., (4, 3, 64), &Device::Cpu)?;
        let b = Tensor::randn(0f32, 1., (4, 7, 64), &Device::Cpu)?;
        let (va, vb) = (a.to_device(&vk)?, b.to_device(&vk)?);
        assert_close(&va.matmul(&vb.t()?)?, &a.matmul(&b.t()?)?, DOT_TOLERANCE)?;
        let w = Tensor::randn(0f32, 1., (128, 64), &Device::Cpu)?;
        let row = a.narrow(1, 0, 1)?;
        assert_close(
            &row.to_device(&vk)?
                .broadcast_matmul(&w.to_device(&vk)?.t()?)?,
            &row.broadcast_matmul(&w.t()?)?,
            DOT_TOLERANCE,
        )?;
        Ok(())
    }

    // argsort against the CPU's: rows sorted in shared memory (up to its cap) and over scratch rows past it, an odd row
    // count, f32 and u32 values (distinct, a shuffled range) and bf16 where a row's range stays distinct, both orders
    fn vulkan_arg_sort_matches_the_cpu() -> Result<()> {
        const BF16_DISTINCT: usize = 256;
        let Some(vk) = device() else { return Ok(()) };
        // a shuffled 0..n, so no two values tie
        let shuffled = |n: usize, seed: usize| -> Vec<u32> {
            let mut v: Vec<u32> = (0..n as u32).collect();
            let mut x = seed as u64 * 0x9e37_79b9 + 1;
            for i in (1..n).rev() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                v.swap(i, (x % (i as u64 + 1)) as usize);
            }
            v
        };
        for (rows, cols) in [(3usize, 7usize), (5, 2000), (2, 2049), (3, 5000)] {
            let values = shuffled(rows * cols, cols);
            let ints = Tensor::from_vec(values.clone(), (rows, cols), &Device::Cpu)?;
            let floats = ints.to_dtype(DType::F32)?.affine(1.0 / 64.0, -16.0)?;
            for (label, t) in [
                ("u32", ints.clone()),
                ("f32", floats.clone()),
                ("bf16", ints.to_dtype(DType::BF16)?),
            ] {
                // bf16 holds the integers exactly only up to 256
                if label == "bf16" && rows * cols > BF16_DISTINCT {
                    continue;
                }
                for asc in [true, false] {
                    let want = t.arg_sort_last_dim(asc)?.to_vec2::<u32>()?;
                    let got = t.to_device(&vk)?.arg_sort_last_dim(asc)?.to_vec2::<u32>()?;
                    assert_eq!(got, want, "{label} {rows}x{cols} asc {asc}");
                }
            }
        }
        Ok(())
    }

    // transposed convs, pools and upsamples against the CPU on what the op matrix leaves out: padding, output padding,
    // dilation, stride past 2, uneven windows and sizes, strided (transposed) inputs and kernels
    fn vulkan_spatial_ops_match_the_cpu() -> Result<()> {
        type Op = fn(&Tensor, &Tensor) -> Result<Tensor>;
        let Some(vk) = device() else { return Ok(()) };
        let r = |shape: &[usize]| Tensor::randn(0f32, 1.0, shape, &Device::Cpu);
        let cases: [(&str, Tensor, Tensor, Op); 12] = [
            // wide enough to run as matmuls
            (
                "conv_transpose1d folded",
                r(&[2, 80, 33])?,
                r(&[80, 20, 12])?,
                |x, k| x.conv_transpose1d(k, 0, 0, 6, 1, 1),
            ),
            (
                "conv_transpose1d folded, padded from a strided input",
                r(&[2, 40, 70])?.t()?,
                r(&[70, 18, 5])?,
                |x, k| x.conv_transpose1d(k, 2, 1, 2, 1, 1),
            ),
            (
                "conv1d unfolded",
                r(&[2, 70, 50])?,
                r(&[24, 70, 7])?,
                |x, k| x.conv1d(k, 3, 2, 3, 1),
            ),
            (
                "conv1d pointwise",
                r(&[2, 50, 70])?.t()?,
                r(&[24, 70, 1])?,
                |x, k| x.conv1d(k, 0, 1, 1, 1),
            ),
            (
                "conv2d unfolded",
                r(&[2, 16, 13, 11])?.t()?,
                r(&[20, 16, 3, 3])?,
                |x, k| x.conv2d(k, 1, 2, 1, 1),
            ),
            (
                "conv_transpose1d",
                r(&[2, 9, 5])?.t()?,
                r(&[3, 5, 4])?.transpose(0, 1)?,
                |x, k| x.conv_transpose1d(k, 2, 1, 3, 2, 1),
            ),
            (
                "conv_transpose2d",
                r(&[2, 4, 6, 5])?.t()?,
                r(&[3, 4, 3, 2])?.transpose(0, 1)?,
                |x, k| x.conv_transpose2d(k, 1, 1, 2, 2),
            ),
            ("avg_pool2d", r(&[2, 3, 9, 11])?.t()?, r(&[1])?, |x, _| {
                x.avg_pool2d_with_stride((3, 2), (2, 3))
            }),
            ("max_pool2d", r(&[2, 3, 9, 11])?.t()?, r(&[1])?, |x, _| {
                x.max_pool2d_with_stride((3, 2), (2, 3))
            }),
            (
                "upsample_nearest2d",
                r(&[2, 3, 7, 5])?.t()?,
                r(&[1])?,
                |x, _| x.upsample_nearest2d(13, 4),
            ),
            (
                "upsample_bilinear2d",
                r(&[2, 3, 7, 5])?.t()?,
                r(&[1])?,
                |x, _| x.upsample_bilinear2d(11, 17, false),
            ),
            (
                "upsample_bilinear2d_corners",
                r(&[2, 3, 7, 5])?.t()?,
                r(&[1])?,
                |x, _| x.upsample_bilinear2d(11, 17, true),
            ),
        ];
        for (name, x, k, op) in cases {
            for (dtype, tol) in [(DType::F32, 1e-4), (DType::BF16, 1e-2)] {
                let (x, k) = (x.to_dtype(dtype)?, k.to_dtype(dtype)?);
                // the CPU's own 16-bit sums are as far off as the device's
                let want = op(&x.to_dtype(DType::F32)?, &k.to_dtype(DType::F32)?)?;
                let got = op(&x.to_device(&vk)?, &k.to_device(&vk)?)?
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?;
                assert_eq!(got.dims(), want.dims(), "{name} {dtype:?}");
                // relative past 1: a bf16 step is 0.125 by 16, which random sums reach now and then
                let scale = (want.abs()? + 1.0)?;
                let err = ((got - &want)?.abs()? / scale)?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(err <= tol, "{name} {dtype:?}: max error {err}");
            }
        }
        Ok(())
    }

    // the scan against its formula over 3 steps of a Mamba-2 hybrid's narrowest, the chunked scan's and the widest
    // state rows, one batch row advancing pool row 1 and one padding row
    fn a_vulkan_scan_step_advances_its_pool_rows() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        for state in [
            16,
            crate::vulkan::SCAN_CHUNKED_STATE,
            crate::vulkan::SCAN_STEP_MAX_STATE,
        ] {
            scan_step_advances_pool_rows(&vk, state)?;
        }
        Ok(())
    }

    fn scan_step_advances_pool_rows(vk: &Device, state: usize) -> Result<()> {
        let (seq, heads, head_dim, groups) = (3usize, 4usize, 8usize, 2usize);
        let r = |shape: &[usize]| Tensor::randn(0f32, 0.5, shape, &Device::Cpu);
        let (x, dt, b, c) = (
            r(&[2, seq, heads, head_dim])?,
            r(&[2, seq, heads])?,
            r(&[2, seq, groups, state])?,
            r(&[2, seq, groups, state])?,
        );
        let (a, d, dt_bias) = ((r(&[heads])?.abs()? * -1.)?, r(&[heads])?, r(&[heads])?);
        let pool = r(&[3, heads, head_dim, state])?;
        let vpool = pool.to_device(vk)?;
        let slots = Tensor::new(&[1u32, u32::MAX], &Device::Cpu)?.to_device(vk)?;
        let on = |t: &Tensor| t.to_device(vk);
        let got = crate::vulkan::ssm_scan_step(&crate::vulkan::ScanStep {
            x: &on(&x)?,
            dt: &on(&dt)?,
            a: &on(&a)?,
            b: &on(&b)?,
            c: &on(&c)?,
            d: &on(&d)?,
            dt_bias: &on(&dt_bias)?,
            dt_range: [0.0, f32::INFINITY],
            pool: &vpool,
            slots: &slots,
        })?
        .flatten_all()?
        .to_vec1::<f32>()?;
        let (xv, dtv, bv, cv) = (
            x.flatten_all()?.to_vec1::<f32>()?,
            dt.flatten_all()?.to_vec1::<f32>()?,
            b.flatten_all()?.to_vec1::<f32>()?,
            c.flatten_all()?.to_vec1::<f32>()?,
        );
        let (av, dv, biasv) = (
            a.to_vec1::<f32>()?,
            d.to_vec1::<f32>()?,
            dt_bias.to_vec1::<f32>()?,
        );
        let mut states = pool.flatten_all()?.to_vec1::<f32>()?;
        let row_len = heads * head_dim * state;
        let step_len = heads * head_dim;
        let mut want = vec![0f32; seq * step_len];
        for t in 0..seq {
            for h in 0..heads {
                let dt_t = (1.0 + (dtv[t * heads + h] + biasv[h]).exp()).ln();
                let decay = (dt_t * av[h]).exp();
                let g = t * groups * state + h / (heads / groups) * state;
                for p in 0..head_dim {
                    let xp = xv[t * step_len + h * head_dim + p];
                    let mut acc = 0f32;
                    for n in 0..state {
                        let at = row_len + (h * head_dim + p) * state + n;
                        states[at] = states[at] * decay + dt_t * xp * bv[g + n];
                        acc += states[at] * cv[g + n];
                    }
                    want[t * step_len + h * head_dim + p] = acc + dv[h] * xp;
                }
            }
        }
        for (i, (g, w)) in got[..seq * step_len].iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= DOT_TOLERANCE * w.abs().max(1.0),
                "{i}: {g} vs {w}"
            );
        }
        assert!(
            got[seq * step_len..].iter().all(|&v| v == 0.0),
            "the padding row scores 0"
        );
        let pool_after = vpool.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(
            &pool_after[..row_len],
            &pool.flatten_all()?.to_vec1::<f32>()?[..row_len],
            "row 0 is untouched"
        );
        for (i, (g, w)) in pool_after[row_len..2 * row_len]
            .iter()
            .zip(&states[row_len..2 * row_len])
            .enumerate()
        {
            assert!(
                (g - w).abs() <= DOT_TOLERANCE * w.abs().max(1.0),
                "state {i}: {g} vs {w}"
            );
        }
        Ok(())
    }

    fn a_vulkan_tensor_takes_in_place_writes() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let dst = Tensor::zeros((3, 4), DType::F32, &vk)?;
        let src = Tensor::ones((3, 2), DType::F32, &vk)?;
        dst.slice_set(&src, 1, 1)?;
        let want = Tensor::zeros((3, 4), DType::F32, &Device::Cpu)?;
        want.slice_set(&Tensor::ones((3, 2), DType::F32, &Device::Cpu)?, 1, 1)?;
        assert_same(&dst, &want)?;
        assert_eq!(
            dst.to_device(&Device::Cpu)?.to_vec2::<f32>()?,
            want.to_vec2::<f32>()?
        );
        Ok(())
    }

    // a direct conv2d against the CPU's: one input channel strided and padded, depthwise, two groups, dilated, and a
    // strided input view; a pointwise conv is a matmul, its inputs rounded to f16 where it runs on matrix cores
    fn vulkan_conv2d_matches_the_cpu() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let check = |x: &Tensor, w: &Tensor, padding, stride, dilation, groups| -> Result<()> {
            let got =
                x.to_device(&vk)?
                    .conv2d(&w.to_device(&vk)?, padding, stride, dilation, groups)?;
            assert_close(
                &got,
                &x.conv2d(w, padding, stride, dilation, groups)?,
                DOT_TOLERANCE,
            )
        };
        let randn = |dims: &[usize]| Tensor::randn(0f32, 1., dims, &Device::Cpu);
        let x1 = randn(&[2, 1, 37, 20])?;
        check(&x1, &randn(&[8, 1, 3, 3])?, 1, 2, 1, 1)?;
        let x8 = randn(&[2, 8, 19, 10])?;
        check(&x8, &randn(&[8, 1, 3, 3])?, 1, 2, 1, 8)?;
        let pointwise = randn(&[16, 8, 1, 1])?;
        let got = x8
            .to_device(&vk)?
            .conv2d(&pointwise.to_device(&vk)?, 0, 1, 1, 1)?;
        // eight input channels: a product too short to take to the matrix cores, so in f32 throughout
        let want = x8.conv2d(&pointwise, 0, 1, 1, 1)?;
        assert_close(&got, &want, DOT_TOLERANCE)?;
        check(&x8, &randn(&[6, 4, 3, 3])?, 2, 1, 2, 2)?;
        check(&x8.transpose(2, 3)?, &randn(&[8, 8, 3, 3])?, 1, 1, 1, 1)?;
        // conv1d as one row: padded along its length alone, strided input, groups, stride and dilation
        let x1d = randn(&[2, 40, 6])?.transpose(1, 2)?;
        for (w, padding, stride, dilation, groups) in [
            (randn(&[5, 6, 3])?, 1, 1, 1, 1),
            (randn(&[6, 2, 3])?, 2, 2, 2, 3),
        ] {
            let got = x1d.to_device(&vk)?.conv1d(
                &w.to_device(&vk)?,
                padding,
                stride,
                dilation,
                groups,
            )?;
            assert_close(
                &got,
                &x1d.conv1d(&w, padding, stride, dilation, groups)?,
                DOT_TOLERANCE,
            )?;
        }
        Ok(())
    }

    // an ordinal the machine has no device for is refused without taking the process's one device, which then opens
    // as vulkan:0, after which another ordinal is refused
    #[test]
    fn vulkan_devices_open_by_ordinal_once_a_process() -> Result<()> {
        let Ok(listed) = crate::vulkan::devices() else {
            return Ok(());
        };
        if listed.is_empty() {
            return Ok(());
        }
        assert!(Device::new_vulkan(listed.len()).is_err());
        let Some(vk) = device() else { return Ok(()) };
        assert!(matches!(
            vk.location(),
            crate::DeviceLocation::Vulkan { gpu_id: 0 }
        ));
        if listed.len() > 1 {
            assert!(Device::new_vulkan(1).is_err());
        }
        Ok(())
    }

    // bf16 and f16 on the device against the CPU: conversions (ties included) and copies bit for bit, the maps and rows
    // within a 16-bit rounding of the CPU's ops, products and convolutions against f32 over the same 16-bit values
    // (matrix-core tiles and the f32 fallback below them)
    fn vulkan_half_ops_match_the_cpu() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        // the halfway points between neighbouring values round to even, as the CPU's; past the range is infinite
        let bf16_ties = [
            0x3f80_8000u32,
            0x3f81_8000,
            0xc000_8000,
            0x7f7f_ffff,
            0x7f80_0000,
            0x0001_2345,
        ];
        let f16_ties = [
            0x3f80_1000u32,
            0x3f80_3000,
            0xc000_2000,
            0x477f_f000,
            0x7f7f_ffff,
            0x3586_37bd,
            0x7f80_0000,
        ];
        half_ops_match_the_cpu(&vk, DType::BF16, &bf16_ties)?;
        half_ops_match_the_cpu(&vk, DType::F16, &f16_ties)
    }

    fn half_ops_match_the_cpu(vk: &Device, bf16: DType, ties: &[u32]) -> Result<()> {
        let vk = vk.clone();
        let randn = |dims: &[usize]| Tensor::randn(0f32, 1., dims, &Device::Cpu);
        let bits = |t: &Tensor| -> Result<Vec<u16>> {
            let t = t.flatten_all()?;
            Ok(match t.dtype() {
                DType::F16 => t
                    .to_vec1::<half::f16>()?
                    .into_iter()
                    .map(half::f16::to_bits)
                    .collect(),
                _ => t
                    .to_vec1::<half::bf16>()?
                    .into_iter()
                    .map(half::bf16::to_bits)
                    .collect(),
            })
        };
        let ties: Vec<f32> = ties.iter().copied().map(f32::from_bits).collect();
        let ties = Tensor::new(ties.as_slice(), &Device::Cpu)?;
        assert_eq!(
            bits(&ties.to_device(&vk)?.to_dtype(bf16)?)?,
            bits(&ties.to_dtype(bf16)?)?
        );
        let a = randn(&[4, 6, 8])?.to_dtype(bf16)?;
        let va = a.to_device(&vk)?;
        let view = |t: &Tensor| t.transpose(0, 2).and_then(|t| t.narrow(1, 1, 3));
        assert_eq!(
            bits(&view(&va)?.contiguous()?)?,
            bits(&view(&a)?.contiguous()?)?
        );
        assert_eq!(
            bits(&view(&va)?.to_dtype(DType::F32)?.to_dtype(bf16)?)?,
            bits(&view(&a)?)?
        );
        assert_eq!(
            bits(&Tensor::cat(&[&va, &va.affine(2., 0.)?], 1)?)?,
            bits(&Tensor::cat(&[&a, &a.affine(2., 0.)?], 1)?)?
        );
        let vz = Tensor::zeros((4, 6, 8), bf16, &vk)?;
        let z = Tensor::zeros((4, 6, 8), bf16, &Device::Cpu)?;
        vz.slice_set(&va.narrow(1, 0, 3)?.contiguous()?, 1, 2)?;
        z.slice_set(&a.narrow(1, 0, 3)?.contiguous()?, 1, 2)?;
        assert_eq!(bits(&vz)?, bits(&z)?);
        let near = |got: &Tensor, want: &Tensor| {
            assert_eq!(got.dtype(), bf16);
            assert_close(
                &got.to_dtype(DType::F32)?,
                &want.to_dtype(DType::F32)?,
                BF16_TOLERANCE,
            )
        };
        let row = randn(&[8])?.to_dtype(bf16)?;
        let vrow = row.to_device(&vk)?;
        near(
            &va.broadcast_mul(&vrow)?
                .to_dtype(DType::F32)?
                .to_dtype(bf16)?,
            &a.broadcast_mul(&row)?,
        )?;
        near(&view(&va)?.exp()?, &view(&a)?.exp()?)?;
        near(&view(&va)?.silu()?, &view(&a)?.silu()?)?;
        near(&((view(&va)? * 3.)? + 0.25)?, &((view(&a)? * 3.)? + 0.25)?)?;
        near(
            &crate::nn::ops::softmax_last_dim(&va)?,
            &crate::nn::ops::softmax_last_dim(&a)?,
        )?;
        let (w, b) = (randn(&[8])?.to_dtype(bf16)?, randn(&[8])?.to_dtype(bf16)?);
        near(
            &crate::nn::ops::layer_norm(&va, &w.to_device(&vk)?, &b.to_device(&vk)?, 1e-5)?,
            &crate::nn::ops::layer_norm(&a, &w, &b, 1e-5)?,
        )?;
        // sums against f32's: the CPU's bf16 sum rounds at every step, the kernels' once
        let f = a.to_dtype(DType::F32)?;
        near(&va.sum_keepdim(2)?, &f.sum_keepdim(2)?)?;
        near(&va.sum_keepdim(1)?, &f.sum_keepdim(1)?)?;
        near(&va.max_keepdim(0)?, &a.max_keepdim(0)?)?;
        assert_eq!(
            va.argmax_keepdim(2)?.to_vec3::<u32>()?,
            a.argmax_keepdim(2)?.to_vec3::<u32>()?
        );
        assert_same(&f.to_device(&vk)?.sum_keepdim(1)?, &f.sum_keepdim(1)?)?;
        let wide = |t: &Tensor| t.to_dtype(DType::F32);
        // a product past the matrix-core tiles and two below them (a short and a long k), each over a transposed weight
        for (m, n, k) in [(300, 260, 200), (2100, 1300, 96), (7, 33, 40), (1, 70, 640)] {
            let (x, w) = (
                randn(&[m, k])?.to_dtype(bf16)?,
                randn(&[n, k])?.to_dtype(bf16)?,
            );
            let got = x.to_device(&vk)?.matmul(&w.to_device(&vk)?.t()?)?;
            assert_eq!(got.dtype(), bf16);
            let want = wide(&x)?.matmul(&wide(&w)?.t()?)?;
            assert_close(&wide(&got)?, &want, BF16_TOLERANCE)?;
        }
        let (x, w) = (
            randn(&[2, 8, 19, 10])?.to_dtype(bf16)?,
            randn(&[8, 1, 3, 3])?.to_dtype(bf16)?,
        );
        let got = x.to_device(&vk)?.conv2d(&w.to_device(&vk)?, 1, 2, 1, 8)?;
        assert_eq!(got.dtype(), bf16);
        assert_close(
            &wide(&got)?,
            &wide(&x)?.conv2d(&wide(&w)?, 1, 2, 1, 8)?,
            BF16_TOLERANCE,
        )?;
        // dense convolutions past UNFOLD_MIN_K run as a matmul over their unfolded input on matrix cores: a conv1d from a
        // strided view, padded, strided and dilated, and a padded strided conv2d over two batches
        let x1d = randn(&[2, 100, 32])?.to_dtype(bf16)?.transpose(1, 2)?;
        for (padding, stride, dilation) in [(1, 1, 1), (2, 2, 2)] {
            let w = randn(&[48, 32, 3])?.to_dtype(bf16)?;
            let got =
                x1d.to_device(&vk)?
                    .conv1d(&w.to_device(&vk)?, padding, stride, dilation, 1)?;
            assert_close(
                &wide(&got)?,
                &wide(&x1d)?.conv1d(&wide(&w)?, padding, stride, dilation, 1)?,
                BF16_TOLERANCE,
            )?;
        }
        let (x, w) = (
            randn(&[2, 16, 21, 18])?.to_dtype(bf16)?,
            randn(&[24, 16, 3, 3])?.to_dtype(bf16)?,
        );
        let got = x.to_device(&vk)?.conv2d(&w.to_device(&vk)?, 1, 2, 1, 1)?;
        assert_close(
            &wide(&got)?,
            &wide(&x)?.conv2d(&wide(&w)?, 1, 2, 1, 1)?,
            BF16_TOLERANCE,
        )?;
        Ok(())
    }

    // relative-position attention against its definition over the same f16-rounded inputs: content and position
    // scores (row i reading position row pos_base - i + j), the softmax and its values; a partial last workgroup (its
    // later subgroups past the positions) and key tile, two heads, head sizes of 128 and 32
    fn relative_position_attention_matches_its_definition() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        if !vk.as_vulkan_device()?.context.has_matrix_cores() {
            return Ok(());
        }
        let f16 = |t: &Tensor| t.to_dtype(DType::F16)?.to_dtype(DType::F32);
        for (t, head) in [(150, 128), (70, 32)] {
            let (heads, p_rows, pos_base) = (2, 2 * t - 1, t - 1);
            let randn =
                |rows: usize| Tensor::randn(0f32, 0.5, (1, heads, rows, head), &Device::Cpu);
            let (qc, qp, k, v, p) = (randn(t)?, randn(t)?, randn(t)?, randn(t)?, randn(p_rows)?);
            let got = crate::vulkan::rel_pos_attn(&crate::vulkan::RelPosAttn {
                q_content: &qc.to_device(&vk)?,
                q_position: &qp.to_device(&vk)?,
                k: &k.to_device(&vk)?,
                v: &v.to_device(&vk)?,
                positions: &p.to_device(&vk)?,
                pos_base,
            })?
            .expect("the device takes it");
            let ids: Vec<u32> = (0..t)
                .flat_map(|i| (0..t).map(move |j| (pos_base - i + j) as u32))
                .collect();
            let ids =
                Tensor::from_vec(ids, (1, 1, t, t), &Device::Cpu)?.repeat((1, heads, 1, 1))?;
            let content = f16(&qc)?.matmul(&f16(&k)?.t()?)?;
            let position = f16(&qp)?
                .matmul(&f16(&p)?.t()?)?
                .contiguous()?
                .gather(&ids, 3)?;
            let probs = crate::nn::ops::softmax_last_dim(&(content + position)?)?;
            let want = probs.matmul(&f16(&v)?)?;
            assert_close(&got, &want, F16_ATTENTION_TOLERANCE)?;
        }
        Ok(())
    }

    // the per-output dot products, which take up to 8 of a column's rows a workgroup: rows across a block's edge, a
    // batch, b transposed, each dtype, k off four values (the one-at-a-time loads); every row is bitwise its one-row
    // product (a verify row is a decode row)
    fn vulkan_dot_matmul_rows_match_their_one_row_products() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            for (batch, m, n, k) in [
                (1usize, 1usize, 37usize, 1000usize),
                (2, 3, 5, 700),
                (1, 8, 40, 5120),
                (3, 11, 7, 300),
                (1, 3, 9, 1001),
            ] {
                let a = Tensor::randn(0f32, 1.0, (batch, m, k), &Device::Cpu)?.to_dtype(dtype)?;
                let b = Tensor::randn(0f32, 1.0, (batch, n, k), &Device::Cpu)?
                    .to_dtype(dtype)?
                    .t()?;
                let (va, vb) = (a.to_device(&vk)?, b.to_device(&vk)?);
                let got = va.matmul(&vb)?;
                let want = a.to_dtype(DType::F32)?.matmul(&b.to_dtype(DType::F32)?)?;
                let tolerance = if dtype == DType::F32 {
                    DOT_TOLERANCE
                } else {
                    BF16_TOLERANCE
                };
                assert_close(&got.to_dtype(DType::F32)?, &want, tolerance)?;
                for row in 0..m {
                    let one = va.narrow(1, row, 1)?.contiguous()?.matmul(&vb)?;
                    let (one, of_all) = (
                        one.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                        got.narrow(1, row, 1)?
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?,
                    );
                    assert_eq!(one, of_all, "{dtype:?} {batch}x{m}x{n}x{k} row {row}");
                }
            }
        }
        Ok(())
    }

    // f32 products against the CPU's over the inputs as the device rounds them: widths that leave c's rows off 16-byte
    // alignment (2T - 1 relative positions), with b along n and transposed, a partial tile and a batch of heads
    fn vulkan_matmul_matches_the_cpu_at_odd_widths() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let rounded = |t: &Tensor| -> Result<Tensor> {
            if vk.as_vulkan_device()?.context.has_matrix_cores() {
                t.to_dtype(DType::F16)?.to_dtype(DType::F32)
            } else {
                Ok(t.clone())
            }
        };
        for (batch, m, n) in [(1usize, 300usize, 599usize), (8, 257, 513), (2, 256, 258)] {
            for transposed in [false, true] {
                let a = Tensor::randn(0f32, 1.0, (batch, m, 128), &Device::Cpu)?;
                let b = if transposed {
                    Tensor::randn(0f32, 1.0, (batch, n, 128), &Device::Cpu)?.t()?
                } else {
                    Tensor::randn(0f32, 1.0, (batch, 128, n), &Device::Cpu)?
                };
                let got = a.to_device(&vk)?.matmul(&b.to_device(&vk)?)?;
                assert_close(&got, &rounded(&a)?.matmul(&rounded(&b)?)?, DOT_TOLERANCE)?;
            }
        }
        Ok(())
    }

    // one head a batch: a transposed operand counts as contiguous whatever stride its dim of one carries
    fn vulkan_matmul_reads_each_batch_of_a_single_head() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        for (batch, heads) in [(3usize, 1usize), (3, 2), (1, 2)] {
            let a = Tensor::randn(0f32, 1.0, (batch, heads, 5, 7), &Device::Cpu)?;
            let b = Tensor::randn(0f32, 1.0, (batch, 7, heads, 6), &Device::Cpu)?;
            let product = |device: &Device| -> Result<Tensor> {
                let b = b.to_device(device)?.transpose(1, 2)?.contiguous()?;
                a.to_device(device)?.matmul(&b)
            };
            assert_close(&product(&vk)?, &product(&Device::Cpu)?, DOT_TOLERANCE)?;
        }
        Ok(())
    }

    // matrix-core matmuls back to back hold their pace: NVIDIA's driver (615.71) once put them through a ~1 s stall
    // (40 ms dispatches) 8-12 s into such work, while command buffers ended on barriers or ran on a graphics queue
    #[test]
    #[ignore = "benchmark"]
    fn matrix_core_matmuls_hold_their_pace() -> Result<()> {
        const SECS: f64 = 20.;
        // clocks ramp from idle over the first dispatches
        const SETTLE_SECS: f64 = 1.;
        const WORST_OVER_MEDIAN: f64 = 8.;
        let Some(vk) = device() else { return Ok(()) };
        if !vk.as_vulkan_device()?.context.has_matrix_cores() {
            return Ok(());
        }
        // a Parakeet FF matmul over 10 minutes
        let a = Tensor::randn(0f32, 1., (7564, 1024), &vk)?.to_dtype(DType::BF16)?;
        let b = Tensor::randn(0f32, 1., (1024, 4096), &vk)?.to_dtype(DType::BF16)?;
        let start = std::time::Instant::now();
        let mut times = vec![];
        while start.elapsed().as_secs_f64() < SECS {
            let t = std::time::Instant::now();
            a.matmul(&b)?;
            vk.synchronize()?;
            if start.elapsed().as_secs_f64() > SETTLE_SECS {
                times.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        let worst = times.iter().copied().fold(0., f64::max);
        times.sort_by(f64::total_cmp);
        let median = times[times.len() / 2];
        eprintln!(
            "{} matmuls: median {median:.3} ms, worst {worst:.3} ms",
            times.len()
        );
        assert!(
            worst < WORST_OVER_MEDIAN * median,
            "a {worst:.1} ms matmul against a {median:.2} ms median"
        );
        Ok(())
    }

    // one Parakeet layer's full attention over 10 minutes (7,564 frames, 8 heads of 128): GPU time a call and the
    // useful rate (content scores, position scores and values, 2 flops a multiply-add each)
    #[test]
    #[ignore = "benchmark"]
    fn relative_position_attention_throughput() -> Result<()> {
        const FRAMES: usize = 7564;
        const HEADS: usize = 8;
        const HEAD: usize = 128;
        const REPEATS: usize = 10;
        let Some(vk) = device() else { return Ok(()) };
        if !vk.as_vulkan_device()?.context.has_matrix_cores() {
            return Ok(());
        }
        let randn = |rows: usize| Tensor::randn(0f32, 0.5, (1, HEADS, rows, HEAD), &vk);
        let (qc, qp, k, v) = (
            randn(FRAMES)?,
            randn(FRAMES)?,
            randn(FRAMES)?,
            randn(FRAMES)?,
        );
        let p = randn(2 * FRAMES - 1)?;
        let call = || -> Result<Tensor> {
            Ok(crate::vulkan::rel_pos_attn(&crate::vulkan::RelPosAttn {
                q_content: &qc,
                q_position: &qp,
                k: &k,
                v: &v,
                positions: &p,
                pos_base: FRAMES - 1,
            })?
            .expect("the device takes it"))
        };
        call()?;
        vk.synchronize()?;
        let start = std::time::Instant::now();
        for _ in 0..REPEATS {
            call()?;
        }
        vk.synchronize()?;
        let secs = start.elapsed().as_secs_f64() / REPEATS as f64;
        let flops = 6.0 * (FRAMES * FRAMES * HEADS * HEAD) as f64;
        println!(
            "relpos attention {FRAMES} x {HEADS} x {HEAD}: {:.2} ms, {:.1} TFLOPS",
            secs * 1e3,
            flops / secs / 1e12
        );
        Ok(())
    }

    // partial last tile, with the model's causal mask and without one, causal without a mask; and decode's one position
    // over a cache (its own kernel), fewer keys than a workgroup's subgroups included. Heads of 16s run on matrix cores
    // where the device has them, in f16. Each again over its operands rounded to bf16 and f16: the f32 call over the
    // same values rounded once, bit for bit where one matrix-core build reads either (decode has its own 16-bit build).
    fn fused_vulkan_attention_matches_its_definition() -> Result<()> {
        // bends these randn scores (scaled, within ~3) well short of saturating them
        const FLASH_TEST_SOFTCAP: f32 = 2.0;
        let Some(vk) = device() else { return Ok(()) };
        for (batch, heads, kv_heads, positions, keys, head_size, masked, causal_only) in [
            (
                2usize, 32usize, 2usize, 75usize, 75usize, 128usize, true, false,
            ),
            (1, 8, 8, 40, 107, 80, true, false),
            (1, 6, 2, 33, 33, 64, false, false),
            (1, 32, 2, 261, 300, 128, false, true),
            (1, 4, 1, 70, 70, 32, true, false),
            (2, 32, 2, 1, 1037, 128, true, false),
            (1, 8, 8, 1, 5, 80, true, false),
            (1, 6, 2, 1, 300, 64, false, false),
        ] {
            let r = |shape: &[usize]| Tensor::randn(0f32, 1.0, shape, &Device::Cpu);
            let q = r(&[batch, heads, positions, head_size])?;
            let k = r(&[batch, kv_heads, keys, head_size])?;
            let v = r(&[batch, kv_heads, keys, head_size])?;
            let offset = keys - positions;
            let causal: Vec<f32> = (0..positions * keys)
                .map(|i| {
                    if i % keys > i / keys + offset {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    }
                })
                .collect();
            let mask = Tensor::from_vec(causal, (positions, keys), &Device::Cpu)?;
            let scale = 1.0 / (head_size as f32).sqrt();
            let group = heads / kv_heads;
            let expand = |t: &Tensor| -> Result<Tensor> {
                t.unsqueeze(2)?
                    .broadcast_as((batch, kv_heads, group, keys, head_size))?
                    .reshape((batch, heads, keys, head_size))
            };
            for softcap in [None, Some(FLASH_TEST_SOFTCAP)] {
                let scores = (q.matmul(&expand(&k)?.t()?)? * f64::from(scale))?;
                let scores = match softcap {
                    Some(cap) => ((scores / f64::from(cap))?.tanh()? * f64::from(cap))?,
                    None => scores,
                };
                let scores = if masked || causal_only {
                    scores.broadcast_add(&mask)?
                } else {
                    scores
                };
                let want = crate::nn::ops::softmax_last_dim(&scores)?.matmul(&expand(&v)?)?;
                let on = |t: &Tensor| t.to_device(&vk);
                let mask_vk = on(&mask)?;
                let got = crate::vulkan::flash_attn(&crate::vulkan::FlashAttn {
                    q: &on(&q)?,
                    k: &on(&k)?,
                    v: &on(&v)?,
                    mask: masked.then_some(&mask_vk),
                    scale,
                    causal: masked || causal_only,
                    sinks: None,
                    softcap,
                })?
                .expect("the kernel takes this shape");
                let on_matrix_cores = positions > 1 && head_size.is_multiple_of(16);
                let tolerance = if on_matrix_cores {
                    F16_ATTENTION_TOLERANCE
                } else {
                    1e-4
                };
                assert_close(&got, &want, tolerance)?;
                for dtype in [DType::BF16, DType::F16] {
                    let rounded = |t: &Tensor| on(&t.to_dtype(dtype)?);
                    let (q16, k16, v16) = (rounded(&q)?, rounded(&k)?, rounded(&v)?);
                    let call = |q: &Tensor, k: &Tensor, v: &Tensor| {
                        crate::vulkan::flash_attn(&crate::vulkan::FlashAttn {
                            q,
                            k,
                            v,
                            mask: masked.then_some(&mask_vk),
                            scale,
                            causal: masked || causal_only,
                            sinks: None,
                            softcap,
                        })
                    };
                    let wide = |t: &Tensor| t.to_dtype(DType::F32);
                    let f32_out = call(&wide(&q16)?, &wide(&k16)?, &wide(&v16)?)?
                        .expect("the kernel takes this shape")
                        .to_dtype(dtype)?;
                    let got = call(&q16, &k16, &v16)?.expect("the kernel takes this shape");
                    assert_eq!(got.dtype(), dtype);
                    if on_matrix_cores {
                        // widened, equal values are equal 16-bit ones
                        let values =
                            |t: &Tensor| t.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>();
                        assert!(
                            values(&got)? == values(&f32_out)?,
                            "{dtype:?} {positions} positions, head {head_size}: not the f32 output rounded"
                        );
                    } else {
                        // one rounding step of an output near 1
                        let step = if dtype == DType::BF16 {
                            1.0 / 128.0
                        } else {
                            1.0 / 1024.0
                        };
                        assert_close(
                            &got.to_dtype(DType::F32)?,
                            &f32_out.to_dtype(DType::F32)?,
                            step,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    // relu(x)^2 in one map against the CPU's relu then sqr, over a strided view
    // a prompt chunk's rows split into pieces, each over its own causal prefix, score as one call does
    fn paged_prefill_in_pieces_matches_one_call() -> Result<()> {
        let Some(vk) = device() else {
            return Ok(());
        };
        const BLOCK: usize = 16;
        const KV_HEADS: usize = 2;
        const HEADS: usize = 8;
        const HEAD: usize = 64;
        // f16 caches hold 8 dimensions a key row
        const X: usize = 8;
        const CONTEXT: usize = 900;
        const ROWS: usize = 37;
        // 8 rows a piece, the last one short
        const PIECE_WORK: usize = 8 * CONTEXT * HEADS * HEAD;
        let blocks = CONTEXT.div_ceil(BLOCK);
        let kc = Tensor::randn(0f32, 1., (blocks, KV_HEADS, HEAD / X, BLOCK, X), &vk)?
            .to_dtype(DType::F16)?;
        let vc =
            Tensor::randn(0f32, 1., (blocks, KV_HEADS, HEAD, BLOCK), &vk)?.to_dtype(DType::F16)?;
        let table: Vec<u32> = (0..blocks as u32).rev().collect();
        let op = crate::vulkan::PagedPrefill {
            window: None,
            q: &Tensor::randn(0f32, 1., (ROWS, HEADS, HEAD), &vk)?,
            key_cache: &kc,
            value_cache: &vc,
            block_table: &Tensor::new(table.as_slice(), &vk)?,
            context: CONTEXT,
            scale: 1.0 / (HEAD as f32).sqrt(),
            keep: None,
            sinks: None,
            softcap: None,
            bidirectional: false,
        };
        let whole = super::paged_prefill_in_pieces(&op, usize::MAX)?;
        let pieces = super::paged_prefill_in_pieces(&op, PIECE_WORK)?;
        assert_same(&pieces, &whole)
    }

    // Head-major transposed queries (the layout paged_attention.rs passes) score identically to row-major queries,
    // both on a single split (direct output) and across multiple splits (paged_decode_reduce with sinks).
    fn paged_prefill_head_major_matches_row_major() -> Result<()> {
        let Some(vk) = device() else {
            return Ok(());
        };
        const BLOCK: usize = 16;
        const KV_HEADS: usize = 2;
        const HEADS: usize = 8;
        const HEAD: usize = 128;
        const X: usize = 8;
        const ROWS: usize = 70;
        let sinks = Tensor::randn(0f32, 0.5, (HEADS,), &vk)?.to_dtype(DType::BF16)?;
        for context in [200usize, 2100usize] {
            let blocks = context.div_ceil(BLOCK);
            let kc = Tensor::randn(0f32, 1., (blocks, KV_HEADS, HEAD / X, BLOCK, X), &vk)?
                .to_dtype(DType::F16)?;
            let vc = Tensor::randn(0f32, 1., (blocks, KV_HEADS, HEAD, BLOCK), &vk)?
                .to_dtype(DType::F16)?;
            let table: Vec<u32> = (0..blocks as u32).rev().collect();
            let table_t = Tensor::new(table.as_slice(), &vk)?;
            let q_hm = Tensor::randn(0f32, 1., (HEADS, ROWS, HEAD), &vk)?
                .to_dtype(DType::BF16)?
                .transpose(0, 1)?;
            let q_rm = q_hm.contiguous()?;
            let run = |q: &Tensor| {
                super::paged_prefill(&crate::vulkan::PagedPrefill {
                    window: None,
                    q,
                    key_cache: &kc,
                    value_cache: &vc,
                    block_table: &table_t,
                    context,
                    scale: 1.0 / (HEAD as f32).sqrt(),
                    keep: None,
                    sinks: Some(&sinks),
                    softcap: None,
                    bidirectional: false,
                })
            };
            let got = run(&q_hm)?;
            let want = run(&q_rm)?;
            assert_eq!(got.dtype(), DType::BF16);
            assert_same(&got.to_dtype(DType::F32)?, &want.to_dtype(DType::F32)?)?;
        }
        Ok(())
    }

    // Contiguous-KV cm2 prompt attention across all four head widths (64, 128, 256, 512), single- and multi-split,
    // causal/bidirectional/window/softcap/sinks, in f32, bf16 and f16.
    fn flash_prompt_cm2_matches_cpu_across_heads_and_modes() -> Result<()> {
        let Some(vk) = device() else {
            return Ok(());
        };
        const SOFTCAP: f32 = 2.0;
        let cases = [
            // (batch, heads, kv_heads, rows, keys, head, window, softcap, sinks, bidirectional)
            (
                2usize, 8usize, 2usize, 37usize, 91usize, 64usize, None, None, true, false,
            ),
            (1, 8, 2, 70, 2080, 128, Some(128), None, true, false),
            (1, 4, 2, 41, 73, 256, None, Some(SOFTCAP), false, false),
            (1, 4, 4, 67, 67, 512, None, None, false, true),
            (1, 8, 1, 35, 99, 512, None, Some(SOFTCAP), false, false),
        ];
        for (batch, heads, kv_heads, rows, keys, head, window, softcap, has_sinks, bidirectional) in
            cases
        {
            let q_cpu = Tensor::randn(0f32, 0.5, (batch, heads, rows, head), &Device::Cpu)?;
            let k_cpu = Tensor::randn(0f32, 0.5, (batch, kv_heads, keys, head), &Device::Cpu)?;
            let v_cpu = Tensor::randn(0f32, 0.5, (batch, kv_heads, keys, head), &Device::Cpu)?;
            let sinks_cpu = has_sinks
                .then(|| Tensor::randn(0f32, 0.5, (heads,), &Device::Cpu))
                .transpose()?;
            let scale = 1.0 / (head as f32).sqrt();
            let group = heads / kv_heads;
            let expand = |t: &Tensor| -> Result<Tensor> {
                t.unsqueeze(2)?
                    .broadcast_as((batch, kv_heads, group, keys, head))?
                    .reshape((batch, heads, keys, head))
            };
            let mut scores = (q_cpu.matmul(&expand(&k_cpu)?.t()?)? * f64::from(scale))?;
            if let Some(cap) = softcap {
                scores = ((scores / f64::from(cap))?.tanh()? * f64::from(cap))?;
            }
            let offset = keys - rows;
            let mask_v: Vec<f32> = (0..rows * keys)
                .map(|i| {
                    let r = i / keys;
                    let c = i % keys;
                    let len = if bidirectional { keys } else { offset + r + 1 };
                    let seen = c < len && window.is_none_or(|w| c + w >= len);
                    if seen { 0.0 } else { f32::NEG_INFINITY }
                })
                .collect();
            let mask = Tensor::from_vec(mask_v, (rows, keys), &Device::Cpu)?;
            scores = scores.broadcast_add(&mask)?;
            let probs = match &sinks_cpu {
                Some(s) => {
                    let s = s
                        .reshape((1, heads, 1, 1))?
                        .broadcast_as((batch, heads, rows, 1))?
                        .contiguous()?;
                    let cat = Tensor::cat(&[&scores, &s], 3)?;
                    crate::nn::ops::softmax_last_dim(&cat)?
                        .narrow(3, 0, keys)?
                        .contiguous()?
                }
                None => crate::nn::ops::softmax_last_dim(&scores)?,
            };
            let want = probs.matmul(&expand(&v_cpu)?)?;
            for dtype in [DType::F32, DType::BF16, DType::F16] {
                let before = crate::vulkan::cpu_fallbacks();
                let q = q_cpu.to_dtype(dtype)?.to_device(&vk)?;
                let k = k_cpu.to_dtype(dtype)?.to_device(&vk)?;
                let v = v_cpu.to_dtype(dtype)?.to_device(&vk)?;
                let sinks = sinks_cpu
                    .as_ref()
                    .map(|s| s.to_dtype(dtype)?.to_device(&vk))
                    .transpose()?;
                let Some(got) = super::paged_prompt_attn(&crate::vulkan::PagedPromptAttn {
                    q: &q,
                    k: &k,
                    v: &v,
                    scale,
                    window,
                    sinks: sinks.as_ref(),
                    softcap,
                    bidirectional,
                })?
                else {
                    continue;
                };
                assert_eq!(got.dtype(), dtype);
                assert_eq!(crate::vulkan::cpu_fallbacks(), before);
                let tol = if dtype == DType::BF16 { 2.5e-2 } else { 1.5e-2 };
                assert_close(&got.to_dtype(DType::F32)?, &want, tol)?;
            }
        }
        Ok(())
    }

    fn a_fused_relu_sqr_matches_relu_then_sqr() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let x = Tensor::randn(0f32, 1.0, (6, 1856), &Device::Cpu)?;
        let want = x.t()?.relu()?.sqr()?.flatten_all()?.to_vec1::<f32>()?;
        let got = crate::nn::ops::relu_sqr(&x.to_device(&vk)?.t()?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(got, want);
        Ok(())
    }

    // Mamba-2's gated RMSNorm in one pass against its composite on the CPU: a decode row and a prompt's rows, groups
    // narrower and wider than a workgroup
    fn a_fused_gated_rmsnorm_matches_its_composite() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let eps = 1e-5f32;
        // the last past 65535 (rows x groups) workgroups, a long prompt's
        let shapes = [
            (1usize, 8usize, 512usize),
            (5, 3, 100),
            (2, 2, 700),
            (8300, 8, 32),
        ];
        for (rows, groups, group_size) in shapes {
            let width = groups * group_size;
            let x = Tensor::randn(0f32, 1.0, (rows, width), &Device::Cpu)?;
            let gate = Tensor::randn(0f32, 2.0, (rows, width), &Device::Cpu)?;
            let weight = Tensor::randn(1f32, 0.3, width, &Device::Cpu)?;
            let gated = (&x * crate::nn::ops::silu(&gate)?)?.reshape((rows, groups, group_size))?;
            let rms = (gated.sqr()?.mean_keepdim(crate::D::Minus1)? + f64::from(eps))?.sqrt()?;
            let want = gated
                .broadcast_div(&rms)?
                .reshape((rows, width))?
                .broadcast_mul(&weight)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let got = crate::vulkan::gated_rmsnorm(
                &x.to_device(&vk)?,
                &gate.to_device(&vk)?,
                &weight.to_device(&vk)?,
                eps,
                group_size,
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                    "{rows}x{groups}x{group_size}: {g} vs {w}"
                );
            }
        }
        Ok(())
    }

    // the device's top-K a row against a sort here: ties to the lower index, masked entries never in the sum
    fn ranked_top_k_matches_a_sort() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let k = crate::vulkan::RANKED_TOP_K;
        // whole 4096-logit chunks, a remainder chunk, and one chunk
        for (rows, vocab, temperature) in [
            (3usize, 131_072usize, 0.7f64),
            (1, 151_936, 0.8),
            (2, 1000, 1.0),
        ] {
            let mut logits =
                Tensor::randn(0f32, 3.0, (rows, vocab), &Device::Cpu)?.to_vec2::<f32>()?;
            for row in logits.iter_mut() {
                // ties straddling the cut, and masked tokens
                for i in (0..vocab).step_by(97).take(200) {
                    row[i] = 5.5;
                }
                for i in (3..vocab).step_by(11) {
                    row[i] = f32::NEG_INFINITY;
                }
            }
            let flat: Vec<f32> = logits.iter().flatten().copied().collect();
            let base = Tensor::from_vec(flat, (rows, vocab), &Device::Cpu)?;
            for dtype in [DType::F32, DType::BF16, DType::F16] {
                let typed = base.to_dtype(dtype)?;
                let expected = typed.to_dtype(DType::F32)?.to_vec2::<f32>()?;
                let packed = crate::vulkan::ranked_top_k(&typed.to_device(&vk)?, temperature)?
                    .to_vec2::<f32>()?;
                for (row, got) in expected.iter().zip(&packed) {
                    let mut order: Vec<usize> = (0..vocab).collect();
                    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
                    let want_idx: Vec<f32> = order[..k].iter().map(|&i| i as f32).collect();
                    let want_val: Vec<f32> = order[..k].iter().map(|&i| row[i]).collect();
                    assert_eq!(&got[k..2 * k], &want_idx[..], "{dtype:?}");
                    assert_eq!(&got[..k], &want_val[..], "{dtype:?}");
                    let inv = (1.0 / temperature) as f32;
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) * inv;
                    let z = row
                        .iter()
                        .filter(|v| v.is_finite())
                        .map(|v| f64::from((v * inv - max).exp()))
                        .sum::<f64>() as f32;
                    assert!(
                        (got[2 * k + 1] - max).abs() < 1e-5,
                        "{dtype:?}: {} vs {max}",
                        got[2 * k + 1]
                    );
                    assert!(
                        (got[2 * k] - z).abs() <= 1e-4 * z,
                        "{dtype:?}: {} vs {z}",
                        got[2 * k]
                    );
                }
            }
        }
        Ok(())
    }

    // Vulkan mask_to_box matches the exact CPU bbox reduction, including empty masks
    fn vulkan_mask_to_box_matches_cpu() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        const H: usize = 12;
        const W: usize = 16;
        let mut rows = vec![-1.0f32; 3 * H * W];
        // row 0: empty (all <= 0); row 1: single pixel at (y=3, x=5); row 2: box x in 2..=11, y in 4..=9
        rows[H * W + 3 * W + 5] = 0.5;
        rows[2 * H * W + 4 * W + 2] = 1.0;
        rows[2 * H * W + 9 * W + 11] = 2.0;
        let masks = Tensor::from_vec(rows, (1, 3, H * W), &vk)?;
        let got = crate::vulkan::mask_to_box(&masks, H, W)?
            .squeeze(0)?
            .to_vec2::<f32>()?;
        let want = [
            [0.0, 0.0, 0.0, 0.0],
            [
                (5.0 / 16.0 + 6.0 / 16.0) * 0.5,
                (3.0 / 12.0 + 4.0 / 12.0) * 0.5,
                1.0 / 16.0,
                1.0 / 12.0,
            ],
            [
                (2.0 / 16.0 + 12.0 / 16.0) * 0.5,
                (4.0 / 12.0 + 10.0 / 12.0) * 0.5,
                10.0 / 16.0,
                6.0 / 12.0,
            ],
        ];
        for (r, (g, w)) in got.iter().zip(&want).enumerate() {
            for (c, (gv, wv)) in g.iter().zip(w).enumerate() {
                assert!((gv - wv).abs() < 1e-6, "row {r} col {c}: {gv} vs {wv}");
            }
        }
        Ok(())
    }

    // Vulkan ms_deform_attn matches CPU bilinear sampling across F32, BF16, and F16
    fn vulkan_ms_deform_attn_matches_cpu() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        const B: usize = 2;
        const Q: usize = 5;
        const H: usize = 3;
        const D: usize = 8;
        const P: usize = 4;
        let levels = [(4usize, 5usize), (2, 3)];
        let s: usize = levels.iter().map(|(h, w)| h * w).sum();
        let l = levels.len();
        let v_cpu = Tensor::randn(0f32, 1.0, (B, s, H, D), &Device::Cpu)?;
        // include out-of-bounds locations to exercise zero-padding
        let loc_cpu = Tensor::rand(-0.2f32, 1.2, (B, Q, H, l, P, 2), &Device::Cpu)?;
        let attn_cpu = Tensor::rand(0f32, 1.0, (B, Q, H, l, P), &Device::Cpu)?;
        for (dtype, tol) in [
            (DType::F32, 1e-5f32),
            (DType::BF16, 2e-2),
            (DType::F16, 5e-3),
        ] {
            let v_t = v_cpu.to_dtype(dtype)?;
            let loc_t = loc_cpu.to_dtype(dtype)?;
            let attn_t = attn_cpu.to_dtype(dtype)?;
            let got = crate::vulkan::ms_deform_attn(
                &v_t.to_device(&vk)?,
                &loc_t.to_device(&vk)?,
                &attn_t.to_device(&vk)?,
                &levels,
            )?;
            assert_eq!(got.dtype(), dtype);
            let got_f = got.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let vf = v_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let lf = loc_t
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let af = attn_t
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let mut starts = Vec::with_capacity(l);
            let mut acc_s = 0;
            for &(lh, lw) in &levels {
                starts.push(acc_s);
                acc_s += lh * lw;
            }
            let mut want = vec![0f32; B * Q * H * D];
            for bqh in 0..B * Q * H {
                let hh = bqh % H;
                let bi = (bqh / H) / Q;
                for (lvl, (&(lh, lw), &start)) in levels.iter().zip(&starts).enumerate() {
                    for pt in 0..P {
                        let sidx = (bqh * l + lvl) * P + pt;
                        let a = af[sidx];
                        let x = lf[sidx * 2] * lw as f32 - 0.5;
                        let y = lf[sidx * 2 + 1] * lh as f32 - 0.5;
                        let (x0, y0) = (x.floor(), y.floor());
                        let (fx, fy) = (x - x0, y - y0);
                        for (dx, dy, bw) in [
                            (0., 0., (1. - fx) * (1. - fy)),
                            (1., 0., fx * (1. - fy)),
                            (0., 1., (1. - fx) * fy),
                            (1., 1., fx * fy),
                        ] {
                            let (xc, yc) = (x0 + dx, y0 + dy);
                            if xc >= 0. && yc >= 0. && xc < lw as f32 && yc < lh as f32 {
                                let pix = yc as usize * lw + xc as usize;
                                let row = ((bi * s + start + pix) * H + hh) * D;
                                for dd in 0..D {
                                    want[bqh * D + dd] += a * bw * vf[row + dd];
                                }
                            }
                        }
                    }
                }
            }
            let max_err = got_f
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs())
                .fold(0f32, f32::max);
            assert!(max_err < tol, "{dtype:?}: max_err {max_err} >= {tol}");
        }
        Ok(())
    }

    // non-contiguous last-dim reductions (e.g. LayerNorm after permute/transpose) stay on Vulkan without host round trips
    fn non_contiguous_last_dim_reduce_stays_on_vulkan() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let base = Tensor::randn(0f32, 1.0, (2, 8, 5, 7), &Device::Cpu)?;
        for (dtype, tol) in [
            (DType::F32, 1e-5f32),
            // one rounding step of a sum past 16 is 0.125 in bf16 and 0.0156 in f16
            (DType::BF16, 1.5e-1),
            (DType::F16, 2e-2),
        ] {
            let typed = base.to_dtype(dtype)?;
            let cpu_f32 = typed.to_dtype(DType::F32)?.permute((0, 2, 3, 1))?;
            let gpu = typed.to_device(&vk)?.permute((0, 2, 3, 1))?;
            let before = crate::vulkan::cpu_fallbacks();
            let got_sum = gpu.sum_keepdim(crate::D::Minus1)?;
            let got_max = gpu.max_keepdim(crate::D::Minus1)?;
            let got_min = gpu.min_keepdim(crate::D::Minus1)?;
            let got_arg = gpu.argmax(crate::D::Minus1)?;
            let got_multi = gpu.sum((2, 1))?;
            assert_eq!(crate::vulkan::cpu_fallbacks(), before, "{dtype:?}");
            let check = |g: &Tensor, w: &Tensor, name: &str| -> Result<()> {
                let want = w.to_dtype(dtype)?.to_dtype(DType::F32)?;
                let err = (g.to_device(&Device::Cpu)?.to_dtype(DType::F32)? - want)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(err < tol, "{dtype:?} {name}: {err}");
                Ok(())
            };
            check(&got_sum, &cpu_f32.sum_keepdim(crate::D::Minus1)?, "sum")?;
            check(&got_max, &cpu_f32.max_keepdim(crate::D::Minus1)?, "max")?;
            check(&got_min, &cpu_f32.min_keepdim(crate::D::Minus1)?, "min")?;
            check(&got_multi, &cpu_f32.sum((2, 1))?, "multi")?;
            assert_eq!(
                got_arg
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<u32>()?,
                cpu_f32
                    .argmax(crate::D::Minus1)?
                    .flatten_all()?
                    .to_vec1::<u32>()?,
                "{dtype:?} argmax"
            );
        }
        Ok(())
    }

    // a prompt long enough to run chunked (a partial last chunk, a padded row) against the same scan in short steps
    fn a_chunked_vulkan_scan_matches_its_steps() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let (seq, heads, head_dim, groups, state) = (
            150usize,
            4usize,
            80usize,
            2usize,
            crate::vulkan::SCAN_CHUNKED_STATE,
        );
        let r = |shape: &[usize]| Tensor::randn(0f32, 0.5, shape, &vk);
        let (x, dt, b, c) = (
            r(&[2, seq, heads, head_dim])?,
            r(&[2, seq, heads])?,
            r(&[2, seq, groups, state])?,
            r(&[2, seq, groups, state])?,
        );
        let (a, d, dt_bias) = ((r(&[heads])?.abs()? * -1.)?, r(&[heads])?, r(&[heads])?);
        let start = r(&[3, heads, head_dim, state])?;
        let slots = Tensor::new(&[2u32, u32::MAX], &vk)?;
        let scan = |pool: &Tensor, from: usize, len: usize| {
            super::scan_step(
                &crate::vulkan::ScanStep {
                    x: &x.narrow(1, from, len)?.contiguous()?,
                    dt: &dt.narrow(1, from, len)?.contiguous()?,
                    a: &a,
                    b: &b.narrow(1, from, len)?.contiguous()?,
                    c: &c.narrow(1, from, len)?.contiguous()?,
                    d: &d,
                    dt_bias: &dt_bias,
                    dt_range: [0.0, f32::INFINITY],
                    pool,
                    slots: &slots,
                },
                true,
            )
        };
        let chunked_pool = start.copy()?;
        let chunked = scan(&chunked_pool, 0, seq)?;
        let stepped_pool = start.copy()?;
        let pieces = [0usize, 40, 70, seq];
        let stepped = Tensor::cat(
            &pieces
                .windows(2)
                .map(|w| scan(&stepped_pool, w[0], w[1] - w[0]))
                .collect::<Result<Vec<_>>>()?,
            1,
        )?;
        assert_close(&chunked, &stepped, 2e-4)?;
        assert_close(&chunked_pool, &stepped_pool, 2e-4)?;
        Ok(())
    }

    // a Nemotron 3.5 Lightning Mamba layer's scan over prompts of a few lengths, serial and chunked
    #[test]
    #[ignore = "benchmark"]
    fn prompt_scan_time() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        let (heads, head_dim, groups, state) =
            (64usize, 64usize, 8usize, crate::vulkan::SCAN_CHUNKED_STATE);
        for (seq, chunked) in [128usize, 512, 1024, 2048, 3072, 4096]
            .into_iter()
            .flat_map(|seq| [(seq, false), (seq, true)])
        {
            let r = |shape: &[usize]| Tensor::randn(0f32, 0.5, shape, &vk);
            let (x, dt, b, c) = (
                r(&[1, seq, heads, head_dim])?,
                r(&[1, seq, heads])?,
                r(&[1, seq, groups, state])?,
                r(&[1, seq, groups, state])?,
            );
            let (a, d, dt_bias) = ((r(&[heads])?.abs()? * -1.)?, r(&[heads])?, r(&[heads])?);
            let pool = Tensor::zeros((1, heads, head_dim, state), DType::F32, &vk)?;
            let slots = Tensor::new(&[0u32], &vk)?;
            let run = || {
                super::scan_step(
                    &crate::vulkan::ScanStep {
                        x: &x,
                        dt: &dt,
                        a: &a,
                        b: &b,
                        c: &c,
                        d: &d,
                        dt_bias: &dt_bias,
                        dt_range: [0.0, f32::INFINITY],
                        pool: &pool,
                        slots: &slots,
                    },
                    chunked,
                )
            };
            // synchronized runs, so each reuses the buffers the last one freed rather than allocating its own
            run()?;
            vk.synchronize()?;
            let start = std::time::Instant::now();
            const RUNS: u32 = 20;
            for _ in 0..RUNS {
                run()?;
                vk.synchronize()?;
            }
            eprintln!(
                "seq {seq} chunked {chunked}: {:.3} ms a scan",
                start.elapsed().as_secs_f64() * 1e3 / f64::from(RUNS)
            );
        }
        Ok(())
    }

    // Mamba-1 per-state A `(heads, state)` over both single-step decode and multi-step prefill, with a padded slot
    fn vulkan_mamba1_scan_matches_cpu() -> Result<()> {
        let Some(vk) = device() else { return Ok(()) };
        const BATCH: usize = 2;
        const HEADS: usize = 64;
        const HEAD_DIM: usize = 1;
        const GROUPS: usize = 1;
        const STATE: usize = 16;
        const POOL_ROWS: usize = 3;
        let slots_vec = [2u32, u32::MAX];
        for seq in [1usize, 13] {
            let x = Tensor::randn(0f32, 0.5, (BATCH, seq, HEADS, HEAD_DIM), &Device::Cpu)?;
            let dt = Tensor::randn(0f32, 0.5, (BATCH, seq, HEADS), &Device::Cpu)?;
            let a = (Tensor::randn(0f32, 0.5, (HEADS, STATE), &Device::Cpu)?.abs()? * -1.0)?;
            let b = Tensor::randn(0f32, 0.5, (BATCH, seq, GROUPS, STATE), &Device::Cpu)?;
            let c = Tensor::randn(0f32, 0.5, (BATCH, seq, GROUPS, STATE), &Device::Cpu)?;
            let d = Tensor::randn(0f32, 0.5, (HEADS,), &Device::Cpu)?;
            let dt_bias = Tensor::randn(0f32, 0.5, (HEADS,), &Device::Cpu)?;
            let pool_init =
                Tensor::randn(0f32, 0.5, (POOL_ROWS, HEADS, HEAD_DIM, STATE), &Device::Cpu)?;
            let pool_vk = pool_init.to_device(&vk)?;
            let got = crate::vulkan::ssm_scan_step(&crate::vulkan::ScanStep {
                x: &x.to_device(&vk)?,
                dt: &dt.to_device(&vk)?,
                a: &a.to_device(&vk)?,
                b: &b.to_device(&vk)?,
                c: &c.to_device(&vk)?,
                d: &d.to_device(&vk)?,
                dt_bias: &dt_bias.to_device(&vk)?,
                dt_range: [1e-3, 1e2],
                pool: &pool_vk,
                slots: &Tensor::new(&slots_vec, &vk)?,
            })?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
            let xv = x.flatten_all()?.to_vec1::<f32>()?;
            let dtv = dt.flatten_all()?.to_vec1::<f32>()?;
            let av = a.flatten_all()?.to_vec1::<f32>()?;
            let bv = b.flatten_all()?.to_vec1::<f32>()?;
            let cv = c.flatten_all()?.to_vec1::<f32>()?;
            let dv = d.to_vec1::<f32>()?;
            let biasv = dt_bias.to_vec1::<f32>()?;
            let mut pool_cpu = pool_init.flatten_all()?.to_vec1::<f32>()?;
            let mut want = vec![0f32; BATCH * seq * HEADS];
            for (bi, &slot) in slots_vec.iter().enumerate() {
                if slot > i32::MAX as u32 {
                    continue;
                }
                let srow = slot as usize * HEADS * STATE;
                for h in 0..HEADS {
                    for t in 0..seq {
                        let step = (bi * seq + t) * HEADS + h;
                        let dt_t = (1.0 + (dtv[step] + biasv[h]).exp()).ln().clamp(1e-3, 1e2);
                        let g = (bi * seq + t) * STATE;
                        let mut acc = 0f32;
                        for n in 0..STATE {
                            let idx = srow + h * STATE + n;
                            pool_cpu[idx] = pool_cpu[idx] * (dt_t * av[h * STATE + n]).exp()
                                + dt_t * xv[step] * bv[g + n];
                            acc += pool_cpu[idx] * cv[g + n];
                        }
                        want[step] = acc + dv[h] * xv[step];
                    }
                }
            }
            let max_y = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs())
                .fold(0f32, f32::max);
            assert!(max_y < 1e-4, "seq {seq}: max_y {max_y}");
            let got_pool = pool_vk
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_p = got_pool
                .iter()
                .zip(&pool_cpu)
                .map(|(g, w)| (g - w).abs())
                .fold(0f32, f32::max);
            assert!(max_p < 1e-4, "seq {seq}: max_pool {max_p}");
        }
        Ok(())
    }

    // the biased decode against attention spelled out on the CPU: Inkling 2's shapes (24 heads over 8, head 128), the
    // cache a view of a longer one, keys past the bias's extent and past the window
    fn biased_decode_matches_its_reference() -> Result<()> {
        let Some(device) = device() else {
            return Ok(());
        };
        const HEADS: usize = 24;
        const KV_HEADS: usize = 8;
        const HEAD: usize = 128;
        const CAPACITY: usize = 2560;
        const EXTENT: usize = 1024;
        for (keys, window) in [(2185, 0), (2185, 1024), (700, 1024), (37, 0)] {
            let cpu = Device::Cpu;
            let q = Tensor::randn(0f32, 1., (1, HEADS, 1, HEAD), &cpu)?;
            let k_full = Tensor::randn(0f32, 1., (1, KV_HEADS, CAPACITY, HEAD), &cpu)?;
            let v_full = Tensor::randn(0f32, 1., (1, KV_HEADS, CAPACITY, HEAD), &cpu)?;
            let bias = Tensor::randn(0f32, 1., (1, HEADS, EXTENT + 1), &cpu)?;
            let scale = 1.0 / (HEAD as f32).sqrt();
            // reference: every key's bias by distance, hidden past the window, the sink a zero-valued logit
            let (b, k, v) = (
                bias.to_vec3::<f32>()?,
                k_full.narrow(2, 0, keys)?,
                v_full.narrow(2, 0, keys)?,
            );
            let mut want = Vec::new();
            for (h, row) in b[0].iter().enumerate() {
                let qh = q.i((0, h, 0))?;
                let kh = k.i((0, h / (HEADS / KV_HEADS)))?;
                let vh = v.i((0, h / (HEADS / KV_HEADS)))?;
                let scores = (kh.matmul(&qh.unsqueeze(1)?)?.squeeze(1)? * f64::from(scale))?
                    .to_vec1::<f32>()?;
                let mut logits = Vec::with_capacity(keys + 1);
                for (key, score) in scores.iter().enumerate() {
                    let distance = keys - 1 - key;
                    let hidden = window != 0 && distance >= window;
                    let rel = if distance < EXTENT {
                        b[0][h][distance]
                    } else {
                        0.0
                    };
                    logits.push(if hidden {
                        f32::NEG_INFINITY
                    } else {
                        score + rel
                    });
                }
                logits.push(row[EXTENT]);
                let probs =
                    crate::nn::ops::softmax_last_dim(&Tensor::new(logits.as_slice(), &cpu)?)?;
                let probs = probs.narrow(0, 0, keys)?.unsqueeze(0)?;
                want.push(probs.matmul(&vh)?.squeeze(0)?);
            }
            let want = Tensor::stack(&want, 0)?.reshape((1, HEADS, 1, HEAD))?;
            let on = |t: &Tensor| t.to_device(&device);
            let k_dev = on(&k_full)?.narrow(2, 0, keys)?;
            let v_dev = on(&v_full)?.narrow(2, 0, keys)?;
            let got = super::biased_decode(&crate::vulkan::BiasedDecode {
                q: &on(&q)?,
                k: &k_dev,
                v: &v_dev,
                bias: &on(&bias)?,
                window,
                scale,
            })?
            .expect("the kernel takes these shapes");
            assert_close(&got, &want.to_device(&device)?, DOT_TOLERANCE)?;
        }
        Ok(())
    }

    // byte copy/fill (including partial unaligned slices), non-multiple-of-4 F32->U8 cast, and 9D strided permute
    fn byte_copy_fill_and_9d_permute_stay_on_vulkan() -> Result<()> {
        let Some(device) = device() else {
            return Ok(());
        };
        let before = crate::vulkan::cpu_fallbacks();

        // U8 partial slice_set must preserve neighboring bytes in the same 32-bit word
        let base_cpu = Tensor::from_vec((0u8..26).collect::<Vec<_>>(), (2, 13), &Device::Cpu)?;
        let patch_cpu = Tensor::from_vec(vec![99u8; 10], (2, 5), &Device::Cpu)?;
        let want_slice = base_cpu.copy()?;
        want_slice.slice_set(&patch_cpu, 1, 1)?;
        let got_slice = base_cpu.to_device(&device)?;
        got_slice.slice_set(&patch_cpu.to_device(&device)?, 1, 1)?;
        assert_eq!(
            got_slice.to_device(&Device::Cpu)?.to_vec2::<u8>()?,
            want_slice.to_vec2::<u8>()?
        );
        // U8 const_set (full and partial strided fill)
        let ones_vk = Tensor::ones((3, 7), DType::U8, &device)?;
        assert_eq!(
            ones_vk
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<u8>()?,
            vec![1u8; 21]
        );

        // U8 permute + contiguous + to_dtype(F32) and U8 cat (copy2d)
        let img_cpu = Tensor::from_vec((0u8..45).collect::<Vec<_>>(), (3, 5, 3), &Device::Cpu)?;
        let img_perm_cpu = img_cpu.permute((2, 0, 1))?.to_dtype(DType::F32)?;
        let img_perm_vk = img_cpu
            .to_device(&device)?
            .permute((2, 0, 1))?
            .to_dtype(DType::F32)?;
        assert_eq!(
            img_perm_vk
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            img_perm_cpu.flatten_all()?.to_vec1::<f32>()?
        );
        let cat_cpu = Tensor::cat(&[&img_cpu, &img_cpu], 1)?;
        let img_vk = img_cpu.to_device(&device)?;
        let cat_vk = Tensor::cat(&[&img_vk, &img_vk], 1)?;
        assert_eq!(
            cat_vk
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<u8>()?,
            cat_cpu.flatten_all()?.to_vec1::<u8>()?
        );

        // F32 -> U8 with non-multiple-of-4 element count
        let f7_cpu = Tensor::from_vec(
            vec![0.0f32, 1.0, 2.7, 255.0, 300.0, -5.0, 42.2],
            (7,),
            &Device::Cpu,
        )?;
        let u7_vk = f7_cpu.to_device(&device)?.to_dtype(DType::U8)?;
        assert_eq!(
            u7_vk.to_device(&Device::Cpu)?.to_vec1::<u8>()?,
            f7_cpu.to_dtype(DType::U8)?.to_vec1::<u8>()?
        );

        // 9D permute exceeding MAX_DIMS=6 (coalescing + outer-slice loop)
        let shape9 = [2usize; 9];
        let perm9 = vec![0, 3, 6, 4, 7, 2, 1, 5, 8];
        let n9: usize = 1 << 9;
        let t9_cpu = Tensor::from_vec(
            (0..n9).map(|i| i as f32).collect::<Vec<_>>(),
            &shape9[..],
            &Device::Cpu,
        )?;
        let p9_cpu = t9_cpu.permute(perm9.clone())?.contiguous()?;
        let p9_vk = t9_cpu.to_device(&device)?.permute(perm9)?.contiguous()?;
        assert_eq!(
            p9_vk
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            p9_cpu.flatten_all()?.to_vec1::<f32>()?
        );

        assert_eq!(crate::vulkan::cpu_fallbacks(), before);
        Ok(())
    }

    // signed i64 compares, binary ops, casts, 64-bit gather, and non-contiguous / i64-indexed index_select
    fn i64_ops_casts_and_select_stay_on_vulkan() -> Result<()> {
        let Some(device) = device() else {
            return Ok(());
        };
        let before = crate::vulkan::cpu_fallbacks();

        let a_vals = vec![
            i64::MIN,
            -(1i64 << 33),
            -5,
            -1,
            0,
            1,
            (1i64 << 32) - 1,
            i64::MAX,
        ];
        let b_vals = vec![i64::MIN, -100, -5, 0, -1, 2, 2, 10];
        let a_cpu = Tensor::from_vec(a_vals.clone(), (2, 4), &Device::Cpu)?;
        let b_cpu = Tensor::from_vec(b_vals.clone(), (2, 4), &Device::Cpu)?;
        let a_vk = a_cpu.to_device(&device)?;
        let b_vk = b_cpu.to_device(&device)?;

        // comparisons
        for (got, want) in [
            (a_vk.eq(&b_vk)?, a_cpu.eq(&b_cpu)?),
            (a_vk.ne(&b_vk)?, a_cpu.ne(&b_cpu)?),
            (a_vk.lt(&b_vk)?, a_cpu.lt(&b_cpu)?),
            (a_vk.le(&b_vk)?, a_cpu.le(&b_cpu)?),
            (a_vk.gt(&b_vk)?, a_cpu.gt(&b_cpu)?),
            (a_vk.ge(&b_vk)?, a_cpu.ge(&b_cpu)?),
        ] {
            assert_eq!(
                got.to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<u8>()?,
                want.flatten_all()?.to_vec1::<u8>()?
            );
        }

        // binary ops (using non-overflowing inputs for add/sub, full range for min/max)
        let s_a = Tensor::from_vec(
            vec![-(1i64 << 33), -1, 0, (1i64 << 32) - 1],
            (4,),
            &Device::Cpu,
        )?;
        let s_b = Tensor::from_vec(vec![5i64, 1, -7, 3], (4,), &Device::Cpu)?;
        let (s_a_vk, s_b_vk) = (s_a.to_device(&device)?, s_b.to_device(&device)?);
        assert_eq!(
            (&s_a_vk + &s_b_vk)?
                .to_device(&Device::Cpu)?
                .to_vec1::<i64>()?,
            (&s_a + &s_b)?.to_vec1::<i64>()?
        );
        assert_eq!(
            (&s_a_vk - &s_b_vk)?
                .to_device(&Device::Cpu)?
                .to_vec1::<i64>()?,
            (&s_a - &s_b)?.to_vec1::<i64>()?
        );
        assert_eq!(
            a_vk.maximum(&b_vk)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<i64>()?,
            a_cpu.maximum(&b_cpu)?.flatten_all()?.to_vec1::<i64>()?
        );
        assert_eq!(
            a_vk.minimum(&b_vk)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<i64>()?,
            a_cpu.minimum(&b_cpu)?.flatten_all()?.to_vec1::<i64>()?
        );

        // i64 <-> f32 / u32 / bf16 casts
        let c_cpu = Tensor::from_vec(vec![-1_000_000i64, -1, 0, 7, 123_456], (5,), &Device::Cpu)?;
        let c_vk = c_cpu.to_device(&device)?;
        assert_eq!(
            c_vk.to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .to_vec1::<f32>()?,
            c_cpu.to_dtype(DType::F32)?.to_vec1::<f32>()?
        );
        assert_eq!(
            c_vk.to_dtype(DType::F32)?
                .to_dtype(DType::I64)?
                .to_device(&Device::Cpu)?
                .to_vec1::<i64>()?,
            c_cpu
                .to_dtype(DType::F32)?
                .to_dtype(DType::I64)?
                .to_vec1::<i64>()?
        );
        let pos_cpu = Tensor::from_vec(vec![0i64, 3, 17, 1024], (4,), &Device::Cpu)?;
        assert_eq!(
            pos_cpu
                .to_device(&device)?
                .to_dtype(DType::U32)?
                .to_device(&Device::Cpu)?
                .to_vec1::<u32>()?,
            pos_cpu.to_dtype(DType::U32)?.to_vec1::<u32>()?
        );

        // 64-bit gather + non-contiguous & i64-indexed index_select
        let g_idx_cpu = Tensor::from_vec(vec![3u32, 0, 2, 1, 1, 2, 0, 3], (2, 4), &Device::Cpu)?;
        let g_vk = a_vk.gather(&g_idx_cpu.to_device(&device)?, 1)?;
        assert_eq!(
            g_vk.to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<i64>()?,
            a_cpu
                .gather(&g_idx_cpu, 1)?
                .flatten_all()?
                .to_vec1::<i64>()?
        );

        let src_f32_cpu = Tensor::from_vec(
            (0..24).map(|i| i as f32).collect::<Vec<_>>(),
            (4, 6),
            &Device::Cpu,
        )?;
        let idx_i64_cpu = Tensor::from_vec(vec![2i64, 0, 3, 1], (4,), &Device::Cpu)?;
        let src_off_cpu = src_f32_cpu.narrow(0, 1, 3)?;
        let got_sel = src_off_cpu
            .to_device(&device)?
            .index_select(&idx_i64_cpu.to_device(&device)?, 1)?;
        let want_sel = src_off_cpu.index_select(&idx_i64_cpu, 1)?;
        assert_eq!(
            got_sel
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            want_sel.flatten_all()?.to_vec1::<f32>()?
        );
        // non-contiguous u32 ids on Vulkan (strided column slice)
        let ids_2d = Tensor::from_vec(vec![2u32, 9, 0, 9, 1, 9], (3, 2), &Device::Cpu)?;
        let ids_nc = ids_2d.i((.., 0))?;
        let got_nc = src_f32_cpu
            .to_device(&device)?
            .index_select(&ids_nc.to_device(&device)?, 0)?;
        let want_nc = src_f32_cpu.index_select(&ids_nc.contiguous()?, 0)?;
        assert_eq!(
            got_nc
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            want_nc.flatten_all()?.to_vec1::<f32>()?
        );

        assert_eq!(crate::vulkan::cpu_fallbacks(), before);
        Ok(())
    }

    // u32/u8 reductions (including non-contiguous slices) and GPU two-pass nonzero across dtypes
    fn u32_u8_reduce_and_nonzero_stay_on_vulkan() -> Result<()> {
        let Some(device) = device() else {
            return Ok(());
        };
        let before = crate::vulkan::cpu_fallbacks();

        // U32 reductions (sum, max, min, argmax, multi-dim)
        let u_cpu = Tensor::from_vec(
            vec![3u32, 9, 1, 9, 4, 2, 7, 7, 0, 5, 8, 6],
            (3, 4),
            &Device::Cpu,
        )?;
        let u_vk = u_cpu.to_device(&device)?;
        assert_eq!(
            u_vk.sum(1)?.to_device(&Device::Cpu)?.to_vec1::<u32>()?,
            u_cpu.sum(1)?.to_vec1::<u32>()?
        );
        assert_eq!(
            u_vk.sum(0)?.to_device(&Device::Cpu)?.to_vec1::<u32>()?,
            u_cpu.sum(0)?.to_vec1::<u32>()?
        );
        assert_eq!(
            u_vk.sum_all()?
                .to_device(&Device::Cpu)?
                .to_scalar::<u32>()?,
            u_cpu.sum_all()?.to_scalar::<u32>()?
        );
        assert_eq!(
            u_vk.max(1)?.to_device(&Device::Cpu)?.to_vec1::<u32>()?,
            u_cpu.max(1)?.to_vec1::<u32>()?
        );
        assert_eq!(
            u_vk.min(1)?.to_device(&Device::Cpu)?.to_vec1::<u32>()?,
            u_cpu.min(1)?.to_vec1::<u32>()?
        );
        assert_eq!(
            u_vk.argmax(1)?.to_device(&Device::Cpu)?.to_vec1::<u32>()?,
            u_cpu.argmax(1)?.to_vec1::<u32>()?
        );

        // U8 reduction on non-contiguous column slice (as siglip's patch_attention_mask.i((.., 0)).sum_all())
        let m_cpu = Tensor::from_vec(vec![1u8, 0, 1, 1, 1, 0, 0, 1, 1], (3, 3), &Device::Cpu)?;
        let m_vk = m_cpu.to_device(&device)?;
        assert_eq!(
            m_vk.i((.., 0))?
                .sum_all()?
                .to_device(&Device::Cpu)?
                .to_scalar::<u8>()?,
            m_cpu.i((.., 0))?.sum_all()?.to_scalar::<u8>()?
        );

        // Two-pass nonzero across U8, U32, I64, F32 (including > 256 multi-workgroup & all-zero)
        let nz_u8_vals: Vec<u8> = (0..1024)
            .map(|i| u8::from(i % 7 == 0 || i == 1023))
            .collect();
        let nz_u8_vk = Tensor::from_vec(nz_u8_vals.clone(), (16, 64), &device)?;
        let got_u8 = crate::vulkan::nonzero(&nz_u8_vk)?
            .to_device(&Device::Cpu)?
            .to_vec2::<u32>()?;
        let want_u8: Vec<Vec<u32>> = nz_u8_vals
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v != 0)
            .map(|(i, _)| vec![(i / 64) as u32, (i % 64) as u32])
            .collect();
        assert_eq!(got_u8, want_u8);

        let zero_vk = Tensor::zeros((4, 8), DType::U8, &device)?;
        assert_eq!(crate::vulkan::nonzero(&zero_vk)?.dims(), &[0, 2]);

        let nz_i64_vk = Tensor::from_vec(vec![0i64, -1, 0, 1i64 << 40, 0, 5], (2, 3), &device)?;
        assert_eq!(
            crate::vulkan::nonzero(&nz_i64_vk)?
                .to_device(&Device::Cpu)?
                .to_vec2::<u32>()?,
            vec![vec![0u32, 1], vec![1, 0], vec![1, 2]]
        );

        let nz_f32_vk = Tensor::from_vec(vec![0.0f32, -0.0, 1.5, -2.5], (4,), &device)?;
        assert_eq!(
            crate::vulkan::nonzero(&nz_f32_vk)?
                .to_device(&Device::Cpu)?
                .to_vec2::<u32>()?,
            vec![vec![2u32], vec![3]]
        );

        assert_eq!(crate::vulkan::cpu_fallbacks(), before);
        Ok(())
    }
}

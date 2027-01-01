//! Vulkan kernels model code calls on tensors directly: Mamba's decode steps on its state pools. Every function errs
//! off a Vulkan build; callers branch on `Device::is_vulkan`.

pub use crate::cpu_fallback::{CpuFallback, TRACE_FALLBACKS_ENV, cpu_fallbacks, note_cpu_fallback};
use crate::{Result, Tensor};

/// Counts the process's Vulkan dispatches by kernel name from now on: a test's proof its kernel ran.
#[cfg(feature = "vulkan")]
pub fn count_dispatches() -> inference_vulkan::kit::DispatchCount {
    inference_vulkan::kit::count_dispatches()
}

/// Set to keep a Vulkan device's prompt matmuls off its matrix cores, on the int8 kernels decode uses.
pub const NO_MATRIX_CORES_ENV: &str = "INFERENCE_VULKAN_NO_COOPMAT";

/// Set to put an integrated GPU's prompt matmuls on its matrix cores too; by default only its prompt attention takes them.
pub const IGPU_MATRIX_CORES_ENV: &str = "INFERENCE_VULKAN_IGPU_COOPMAT";

/// Whether `device` is a discrete Vulkan GPU, with memory of its own rather than an iGPU's share of the host's.
pub fn is_discrete(device: &crate::Device) -> bool {
    #[cfg(feature = "vulkan")]
    return device
        .as_vulkan_device()
        .is_ok_and(|d| !d.context().is_unified());
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = device;
        false
    }
}

/// Peak live pooled (activation/scratch) bytes observed on `device` so far (`0` if none or non-Vulkan).
pub fn activation_high_water_bytes(device: &crate::Device) -> usize {
    #[cfg(feature = "vulkan")]
    return device.as_vulkan_device().map_or(0, |d| {
        d.context().device().activation_high_water_bytes() as usize
    });
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = device;
        0
    }
}

/// Sets the upper bound (in bytes) on total arena blocks a discrete Vulkan device may open.
pub fn set_arena_cap(device: &crate::Device, bytes: usize) {
    #[cfg(feature = "vulkan")]
    if let Ok(d) = device.as_vulkan_device() {
        d.context().device().set_arena_cap(bytes as u64);
    }
    #[cfg(not(feature = "vulkan"))]
    let _ = (device, bytes);
}

/// Whether `device` is a Vulkan GPU with matrix cores (cooperative matrices), which its f32 matmuls round to f16 on
/// and which take f16 weights in place (an iGPU's prompt matmuls of quantized weights stay off them).
pub fn has_matrix_cores(device: &crate::Device) -> bool {
    #[cfg(feature = "vulkan")]
    return device
        .as_vulkan_device()
        .is_ok_and(|d| d.context().has_matrix_cores());
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = device;
        false
    }
}

/// The most states a Mamba head's row holds that [`ssm_scan_step`] takes (its lanes a row times states a lane).
pub const SCAN_STEP_MAX_STATE: usize = 256;
/// The states a row holds for [`ssm_scan_step`]'s chunked prompt scan; other widths step through the prompt.
pub const SCAN_CHUNKED_STATE: usize = 128;

/// `seq` steps of Mamba's selective scan: `x` `(batch, seq, heads, head_dim)`, `dt` `(batch, seq, heads)`, `b` and
/// `c` `(batch, seq, groups, state)`, `d` and `dt_bias` `(heads,)`, and `a` `(heads,)` (Mamba-2) or `(heads, state)`
/// (Mamba-1), all f32; the pool `(rows, heads, head_dim, state)` advances in place at the u32 `slots` rows.
pub struct ScanStep<'a> {
    pub x: &'a Tensor,
    pub dt: &'a Tensor,
    pub a: &'a Tensor,
    pub b: &'a Tensor,
    pub c: &'a Tensor,
    pub d: &'a Tensor,
    pub dt_bias: &'a Tensor,
    pub dt_range: [f32; 2],
    pub pool: &'a Tensor,
    pub slots: &'a Tensor,
}

/// The scan's `y`, `(batch, seq, heads, head_dim)`.
pub fn ssm_scan_step(step: &ScanStep<'_>) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::ssm_scan_step(step);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = step;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

thread_local! {
    static EXACT_F32_PRODUCTS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Runs `f` with this thread's f32 matmuls in f32 throughout: on matrix cores a product's inputs round to f16, which
/// for an MoE router's logits is enough to move its choice of experts.
pub fn exact_f32_products<T>(f: impl FnOnce() -> T) -> T {
    EXACT_F32_PRODUCTS.with(|depth| depth.set(depth.get() + 1));
    let out = f();
    EXACT_F32_PRODUCTS.with(|depth| depth.set(depth.get() - 1));
    out
}

#[cfg(feature = "vulkan")]
pub(crate) fn exact_f32_products_active() -> bool {
    EXACT_F32_PRODUCTS.with(|depth| depth.get() > 0)
}

/// A route id [`BlockWeight::expert_mat_vec_skipping`] gives zeros for, reading no weights.
pub const SKIP_ROUTE: u32 = u32::MAX;

#[cfg(feature = "vulkan")]
const _: () = assert!(SKIP_ROUTE == inference_vulkan::MOE_SKIP_ROUTE);

/// The most routes [`BlockWeight::expert_mat_vec_split`] takes: a decode or verify step's, the matvec's reach.
pub const SPLIT_MAX_ROUTES: usize = 64;

// how an expert matvec's routes read: one stack; one whose skipped routes give zeros, or keep `into`'s rows; or two,
// the second (host) for ids at or past `base`, copied into `dst`'s slots
enum Routing<'a> {
    Plain,
    Skips,
    SkipsInto(&'a Tensor),
    Split(&'a BlockWeight, usize, Option<&'a Tensor>),
}

#[cfg(feature = "vulkan")]
const _: () = assert!(SPLIT_MAX_ROUTES == inference_vulkan::MOE_TILED_MIN_SLOTS);

/// The `bits` a Vulkan NVFP4 KV cache reports (inference_paged_attn's `kv_quant::NVFP4_BITS`).
pub const NVFP4_KV_BITS: u32 = 16;

#[cfg(feature = "vulkan")]
const _: () = assert!(NVFP4_KV_BITS == inference_vulkan::NVFP4_BITS);

/// `values` written into a contiguous u32 Vulkan tensor from element `at`, ordered on the stream after the work recorded
/// before it, in place: a table later work reads.
pub fn write_u32(t: &Tensor, at: usize, values: &[u32]) -> Result<()> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::write_u32(t, at, values);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (t, at, values);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// The most victim slots [`offload_route`] takes a step.
pub const OFFLOAD_MAX_VICTIMS: usize = 8;

#[cfg(feature = "vulkan")]
const _: () = assert!(OFFLOAD_MAX_VICTIMS == inference_vulkan::OFFLOAD_MAX_VICTIMS);

/// An offloaded layer's device state, u32 tensors from their buffers' starts: `table` (expert -> cached slot or
/// `host_base + expert`), `cache_table` and `host_table` (expert -> slot or itself, else [`SKIP_ROUTE`]), `owners`
/// (slot -> expert or [`SKIP_ROUTE`]), the `victims` slots the host offers and `admitted` (2 a victim).
pub struct OffloadTables<'a> {
    pub table: &'a Tensor,
    pub cache_table: &'a Tensor,
    pub host_table: &'a Tensor,
    pub owners: &'a Tensor,
    pub victims: &'a Tensor,
    pub admitted: &'a Tensor,
    pub host_base: usize,
}

/// An offloaded layer's decode routes for `ids` (u32, at most [`SPLIT_MAX_ROUTES`]): `(routed, dst)`, the ids
/// [`BlockWeight::expert_mat_vec_split`] reads and each route's slot to copy its missed expert into, the victims'
/// admissions applied to `tables` on the device.
pub fn offload_route(ids: &Tensor, tables: &OffloadTables<'_>) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::offload_route(ids, tables);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (ids, tables);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// A contiguous u32 Vulkan tensor copied to host memory on the stream, read once that copy has run, never waited for.
pub struct HostCopy {
    #[cfg(feature = "vulkan")]
    pub(crate) buffer: std::sync::Arc<inference_vulkan::Buffer>,
    #[cfg(feature = "vulkan")]
    pub(crate) context: std::sync::Arc<inference_vulkan::Context>,
    #[cfg(feature = "vulkan")]
    pub(crate) batch: inference_vulkan::Batch,
    #[cfg(feature = "vulkan")]
    pub(crate) words: usize,
}

impl HostCopy {
    pub fn new(t: &Tensor) -> Result<Self> {
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::copy_to_host(t);
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = t;
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    /// The values, waiting for the copy to run.
    pub fn read(&self) -> Result<Vec<u32>> {
        #[cfg(feature = "vulkan")]
        {
            self.context
                .wait_batch(self.batch)
                .map_err(crate::vulkan_backend::vk_err)?;
            Ok(self.try_read().unwrap_or_default())
        }
        #[cfg(not(feature = "vulkan"))]
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }

    /// The values, once the copy has run; `None` while it has not.
    pub fn try_read(&self) -> Option<Vec<u32>> {
        #[cfg(feature = "vulkan")]
        {
            if !self.context.finished_batch(self.batch) {
                return None;
            }
            let mut bytes = vec![0u8; self.words * 4];
            self.buffer.read_mapped(&mut bytes).ok()?;
            Some(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| u32::from_le_bytes(*b))
                    .collect(),
            )
        }
        #[cfg(not(feature = "vulkan"))]
        None
    }
}

/// The block types a [`BlockWeight`] takes, as ggml stores them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    Q8_0,
    Q5_0,
    Q4_0,
    Q4_1,
    Q5_1,
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
    Iq3S,
    Q3K,
    Mxfp4,
    Iq4Nl,
    Iq4Ks,
    Nvfp4,
    Q2K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq1S,
    Iq1M,
    Iq2K,
    Iq3K,
    Iq4K,
    Iq2Ks,
    Iq3Ks,
    Iq4Kss,
    Iq2Kl,
    Iq1Kt,
    Iq2Kt,
    Iq3Kt,
    Iq4Kt,
    Iq5K,
    Iq6K,
    Iq5Ks,
    Tq1_0,
    Tq2_0,
    Q1_0,
    Q2_0,
    Ptq1_0,
}

/// What the inputs of a stack with a scale per row take before its matvec, their product's scales the reciprocal: such
/// blocks run to 2688 before the scale, and the matrix cores' prompt tiles sum in f16.
pub const ROW_SCALED_INPUT: f64 = 1.0 / 256.0;

/// A weight of ggml blocks in a Vulkan device's memory: `(experts, rows, cols)`, one expert for a dense matrix.
#[derive(Clone)]
pub struct BlockWeight {
    #[cfg(feature = "vulkan")]
    buffer: std::sync::Arc<inference_vulkan::Buffer>,
    kind: BlockKind,
    dims: (usize, usize, usize),
}

impl std::fmt::Debug for BlockWeight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockWeight")
            .field("kind", &self.kind)
            .field("dims", &self.dims)
            .finish()
    }
}

impl BlockWeight {
    /// `bytes` (row-major blocks, `experts * rows` rows of `cols`) copied to `device`'s memory.
    pub fn new(
        device: &crate::Device,
        kind: BlockKind,
        dims: (usize, usize, usize),
        bytes: &[u8],
    ) -> Result<Self> {
        #[cfg(feature = "vulkan")]
        return Ok(Self {
            buffer: crate::vulkan_backend::block_weight(device, kind, dims, bytes)?,
            kind,
            dims,
        });
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (device, kind, dims, bytes);
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    /// The blocks read back as the file holds them (MXFP4's scale back to one byte); IQ4_KS's regrouped ones error.
    pub fn file_bytes(&self) -> Result<Vec<u8>> {
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::block_weight_file_bytes(&self.buffer, self.kind, self.dims);
        #[cfg(not(feature = "vulkan"))]
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }

    /// As [`Self::new`], in host memory the device reads over the bus rather than in its own.
    pub fn new_in_host(
        device: &crate::Device,
        kind: BlockKind,
        dims: (usize, usize, usize),
        bytes: &[u8],
    ) -> Result<Self> {
        #[cfg(feature = "vulkan")]
        return Ok(Self {
            buffer: crate::vulkan_backend::host_block_weight(device, kind, dims, bytes)?,
            kind,
            dims,
        });
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (device, kind, dims, bytes);
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    /// `experts` zeroed experts of `(rows, cols)` in `device`'s memory, which [`Self::copy_expert_from`] fills.
    pub fn zeros(
        device: &crate::Device,
        kind: BlockKind,
        dims: (usize, usize, usize),
    ) -> Result<Self> {
        #[cfg(feature = "vulkan")]
        return Ok(Self {
            buffer: crate::vulkan_backend::zeroed_block_weight(device, kind, dims)?,
            kind,
            dims,
        });
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (device, kind, dims);
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    /// A stack of `dims` experts in device memory from the pool, unwritten: for [`Self::copy_experts_from`] to fill.
    pub fn uninit(
        device: &crate::Device,
        kind: BlockKind,
        dims: (usize, usize, usize),
    ) -> Result<Self> {
        #[cfg(feature = "vulkan")]
        return Ok(Self {
            buffer: crate::vulkan_backend::uninit_block_weight(device, kind, dims)?,
            kind,
            dims,
        });
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (device, kind, dims);
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    pub fn kind(&self) -> BlockKind {
        self.kind
    }

    /// Expert `expert` of `src` (another stack of this kind and expert shape) copied into this stack's `slot`, on the
    /// device and ordered on the stream after the work recorded before it.
    pub fn copy_expert_from(&self, slot: usize, src: &Self, expert: usize) -> Result<()> {
        if src.kind != self.kind {
            crate::bail!(
                "a {:?} expert does not copy into a {:?} stack",
                src.kind,
                self.kind
            );
        }
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::copy_block_expert(
            &self.buffer,
            &src.buffer,
            self.kind,
            (self.dims, slot),
            (src.dims, expert),
        );
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (slot, expert);
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    /// [`Self::copy_expert_from`] for each `(slot, expert)` of `pairs`, in one transfer.
    pub fn copy_experts_from(&self, src: &Self, pairs: &[(usize, usize)]) -> Result<()> {
        if src.kind != self.kind {
            crate::bail!(
                "a {:?} expert does not copy into a {:?} stack",
                src.kind,
                self.kind
            );
        }
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::copy_block_experts(
            &self.buffer,
            &src.buffer,
            self.kind,
            (self.dims, src.dims),
            pairs,
        );
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = pairs;
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn from_buffer(
        buffer: std::sync::Arc<inference_vulkan::Buffer>,
        ty: inference_vulkan::BlockType,
        dims: (usize, usize, usize),
    ) -> Self {
        Self {
            buffer,
            kind: crate::vulkan_backend::block_kind(ty),
            dims,
        }
    }

    pub fn dims(&self) -> (usize, usize, usize) {
        self.dims
    }

    /// `act(x G^T) * (x U^T)` for this gate and `up`, dense weights of one shape and kind, as one matvec: `None` unless
    /// `x` is a decode's few contiguous f32 or bf16 rows on Vulkan, the output its dtype.
    pub fn glu_mat_vec(
        &self,
        up: &Self,
        x: &Tensor,
        act: GluAct,
        scales: [f32; 2],
    ) -> Result<Option<Tensor>> {
        if self.kind != up.kind || self.dims != up.dims || self.dims.0 != 1 {
            return Ok(None);
        }
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::glu_mat_vec(
            x,
            (&self.buffer, &up.buffer),
            crate::vulkan_backend::block_type(self.kind),
            (self.dims.1, self.dims.2),
            act,
            scales,
        );
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (x, act, scales);
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    /// `x W^T` for a dense Q8_0 weight and up to 8 f32 rows of `x`, the activations kept f32 rather than quantized to
    /// 8 bits; `None` for another type or more rows.
    pub fn mat_vec_exact(&self, x: &Tensor) -> Result<Option<Tensor>> {
        if self.kind != BlockKind::Q8_0 || self.dims.0 != 1 {
            return Ok(None);
        }
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::mat_vec_exact(&self.buffer, (self.dims.1, self.dims.2), x);
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = x;
            Ok(None)
        }
    }

    /// `x W^T` and `x V^T` for two dense Q8_0 weights of the same width in one dispatch (two small projections of one
    /// input, together enough rows to fill the GPU), the activations kept f32; `None` where either has no exact path.
    /// With `inject_scale`, the second comes out as `2 sigmoid(scale x V^T)` (a hyper-connection's inject weights).
    pub fn mat_vec_exact_pair(
        &self,
        other: &Self,
        inject_scale: Option<f32>,
        x: &Tensor,
    ) -> Result<Option<(Tensor, Tensor)>> {
        if self.kind != BlockKind::Q8_0
            || other.kind != BlockKind::Q8_0
            || self.dims.0 != 1
            || other.dims.0 != 1
            || self.dims.2 != other.dims.2
        {
            return Ok(None);
        }
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::mat_vec_exact_pair(
            (&self.buffer, self.dims.1),
            (&other.buffer, other.dims.1),
            self.dims.2,
            inject_scale,
            x,
        );
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (x, inject_scale);
            Ok(None)
        }
    }

    /// `y[slot] = W[ids[slot]] x[slot / x_div]`: `x` f32, bf16 or f16 rows of `cols`, `ids` u32 `(tokens, k)`; `(slots,
    /// rows)` f32.
    pub fn expert_mat_vec(&self, x: &Tensor, ids: &Tensor, x_div: usize) -> Result<Tensor> {
        self.routed(x, ids, x_div, Routing::Plain)
    }

    /// As [`Self::expert_mat_vec`], with `ids` that may be [`SKIP_ROUTE`], whose rows are zeros.
    pub fn expert_mat_vec_skipping(
        &self,
        x: &Tensor,
        ids: &Tensor,
        x_div: usize,
    ) -> Result<Tensor> {
        self.routed(x, ids, x_div, Routing::Skips)
    }

    /// As [`Self::expert_mat_vec_skipping`], writing the routes this stack serves into `into` (`(slots, rows)` f32,
    /// another stack's output for the routes skipped here, which keep their rows) and returning it. Past
    /// [`SPLIT_MAX_ROUTES`] routes only. Each route's row comes from one stack, so no sum changes with which stack
    /// served it.
    pub fn expert_mat_vec_skipping_into(
        &self,
        x: &Tensor,
        ids: &Tensor,
        x_div: usize,
        into: &Tensor,
    ) -> Result<Tensor> {
        self.routed(x, ids, x_div, Routing::SkipsInto(into))
    }

    /// As [`Self::expert_mat_vec`] over this stack and `host` (the same type and shape): an id at or past `base`
    /// reads `host`'s expert `id - base`, copied into the slot of this stack `dst` names for its route (u32 a route,
    /// [`offload_route`]'s) if any. For a decode's few routes.
    pub fn expert_mat_vec_split(
        &self,
        host: &Self,
        base: usize,
        x: &Tensor,
        ids: &Tensor,
        x_div: usize,
        dst: Option<&Tensor>,
    ) -> Result<Tensor> {
        if host.kind != self.kind || host.dims.1 != self.dims.1 || host.dims.2 != self.dims.2 {
            crate::bail!("a split expert matvec over stacks of different shapes");
        }
        self.routed(x, ids, x_div, Routing::Split(host, base, dst))
    }

    fn routed(
        &self,
        x: &Tensor,
        ids: &Tensor,
        x_div: usize,
        routing: Routing<'_>,
    ) -> Result<Tensor> {
        let (skips, into, host) = match routing {
            Routing::Plain => (false, None, None),
            Routing::Skips => (true, None, None),
            Routing::SkipsInto(into) => (true, Some(into), None),
            Routing::Split(host, base, dst) => (false, None, Some((host, base, dst))),
        };
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::expert_mat_vec(
            &self.buffer,
            crate::vulkan_backend::block_type(self.kind),
            self.dims,
            &match x.dtype() {
                crate::DType::BF16 | crate::DType::F16 => x.contiguous()?,
                _ => x.to_dtype(crate::DType::F32)?.contiguous()?,
            },
            crate::vulkan_backend::ExpertRoutes {
                ids: &ids.to_dtype(crate::DType::U32)?.contiguous()?,
                x_div,
                skips,
                into,
                host: host.map(|(host, base, dst)| crate::vulkan_backend::SplitHost {
                    buffer: &host.buffer,
                    experts: host.dims.0,
                    base,
                    dst,
                }),
            },
        );
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (x, ids, x_div, skips, into, host);
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    /// The first expert's rows at the u32 `ids`, dequantized: `(ids, cols)` f32.
    pub fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::block_embedding(
            &self.buffer,
            crate::vulkan_backend::block_type(self.kind),
            (self.dims.1, self.dims.2),
            ids,
        );
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = ids;
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    /// `x (.., cols)` times the first expert's matrix transposed: `(.., rows)`, bf16 for bf16 `x`, else f32.
    pub fn matmul(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::block_matmul(
            &self.buffer,
            crate::vulkan_backend::block_type(self.kind),
            (self.dims.1, self.dims.2),
            x,
        );
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = x;
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }
}

/// RoPE as inference_quant's CPU kernel takes it: `x` `(batch, heads, seq, head_dim)`, `cos`/`sin` `(rows, rot)` rows
/// a position (`positions` `(batch seq,)` u32 picks them), a token (`batch seq` rows) or a sequence index (`seq` rows);
/// `None` where the device or dtypes have no kernel.
pub fn rope(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    positions: Option<&Tensor>,
    is_neox: bool,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::rope(x, cos, sin, positions, is_neox);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (x, cos, sin, positions, is_neox);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Gated DeltaNet's recurrence from the convolved `mixed` `(batch, seq, conv_dim)` (q and k `k_heads * head_k` each,
/// then v), `b` and `a` `(batch, seq, v_heads)` (f32 or bf16, the output's dtype), `a_log` and `dt_bias` `(v_heads,)`
/// f32, over `state` `(batch, v_heads, head_k, head_v)` f32 key-major; value head h reads key head h % k_heads when
/// `tiled`, else h / (v_heads / k_heads). `None` where the device has no kernel for the widths.
pub struct GdnRecurrence<'a> {
    pub mixed: &'a Tensor,
    pub b: &'a Tensor,
    pub a: &'a Tensor,
    pub a_log: &'a Tensor,
    pub dt_bias: &'a Tensor,
    pub state: &'a Tensor,
    pub k_heads: usize,
    pub tiled: bool,
    pub eps: f32,
    /// advance `state`'s own storage (a contiguous f32 view nothing else reads), returning it
    pub in_place: bool,
}

/// Kimi Delta Attention's recurrence and output norm: q, k, v, f, gate `(batch, seq, heads * head)` and b
/// `(batch, seq, heads)` in the activations' dtype, dt_bias `(heads * head)`, a_log `(heads)` and norm_w `(head)`,
/// `state` f32 `(rows, heads, head, head)` (contiguous, advanced in place), each sequence's row from `slots` or its
/// own index.
pub struct Kda<'a> {
    pub q: &'a Tensor,
    pub k: &'a Tensor,
    pub v: &'a Tensor,
    pub f: &'a Tensor,
    pub gate: &'a Tensor,
    pub b: &'a Tensor,
    pub dt_bias: &'a Tensor,
    pub a_log: &'a Tensor,
    pub norm_w: &'a Tensor,
    pub slots: Option<&'a Tensor>,
    pub state: &'a Tensor,
    pub heads: usize,
    pub head: usize,
    pub norm_eps: f32,
    pub gate_lower_bound: Option<f32>,
}

/// [`Kda`]'s output `(batch, seq, heads * head)` in the activations' dtype; `None` where the device has no kernel.
pub fn kda(op: &Kda<'_>) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::kda(op);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = op;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Which RWKV time-mix [`RwkvTimeMix`] runs, and what its slots hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RwkvMix {
    /// inputs r, w, k, v, a, then the gate, the first layer's v and the value mix's LoRA output where present; vectors
    /// k_k, k_a, r_k, then the group norm's weight and bias where present
    Rwkv7,
    /// inputs r, k, v, the decay before its exps and the gate before its SiLU; vectors time_first and the group norm's
    /// weight and bias
    Rwkv6,
    /// inputs r, k, v, the decay before its exps and the gate before its sigmoid, k and v `kv_heads * head` wide
    Qrwkv6,
}

/// An RWKV time-mix between its projections and the output projection: the inputs `(batch, seq, heads * head)` in the
/// activations' dtype, the vectors `(heads * head)`, `state` f32 `(batch, heads, head, head)` (contiguous, advanced in
/// place).
pub struct RwkvTimeMix<'a> {
    pub mix: RwkvMix,
    pub inputs: [Option<&'a Tensor>; 8],
    pub vectors: [Option<&'a Tensor>; 5],
    pub state: &'a Tensor,
    pub heads: usize,
    pub kv_heads: usize,
    pub head: usize,
    pub norm_eps: f32,
}

/// [`RwkvTimeMix`]'s output `(batch, seq, heads * head)` in the activations' dtype; `None` where the device has no
/// kernel.
pub fn rwkv_time_mix(op: &RwkvTimeMix<'_>) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::rwkv_time_mix(op);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = op;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// The recurrence's output `(batch, seq, v_heads, head_v)` and the advanced state.
pub fn gdn_recurrence(op: &GdnRecurrence<'_>) -> Result<Option<(Tensor, Tensor)>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::gdn_recurrence(op);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = op;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// What `device`'s stream (this thread's) recorded between [`begin_capture`] and [`Capturing::finish`], which [`replay`]
/// submits again: the same buffers read and written, so inputs are rewritten in place before each replay.
#[cfg(feature = "vulkan")]
pub struct Capture {
    capture: inference_vulkan::Capture,
    context: std::sync::Arc<inference_vulkan::Context>,
}

#[cfg(feature = "vulkan")]
impl Capture {
    pub fn dispatches(&self) -> usize {
        self.capture.dispatches()
    }
}

// the captures begun so far, which number them
#[cfg(feature = "vulkan")]
static CAPTURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "vulkan")]
thread_local! {
    static LATEST_CAPTURE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// This thread's open capture. Dropped before [`Self::finish`], as by an error or a panic, it ends and discards it.
#[cfg(feature = "vulkan")]
#[must_use = "a capture ends when this drops"]
pub struct Capturing {
    context: std::sync::Arc<inference_vulkan::Context>,
    finished: bool,
}

#[cfg(feature = "vulkan")]
impl Capturing {
    pub fn finish(mut self) -> Result<Capture> {
        self.finished = true;
        let capture = self.context.end_capture().map_err(crate::Error::wrap)?;
        Ok(Capture {
            capture,
            context: self.context.clone(),
        })
    }
}

#[cfg(feature = "vulkan")]
impl Drop for Capturing {
    fn drop(&mut self) {
        if !self.finished {
            self.context.discard_capture();
        }
    }
}

/// Starts keeping what this thread records on `device` rather than running it; reads back and uploads fail until
/// [`Capturing::finish`].
#[cfg(feature = "vulkan")]
pub fn begin_capture(device: &crate::Device) -> Result<Capturing> {
    let context = device.as_vulkan_device()?.context().clone();
    context.begin_capture().map_err(crate::Error::wrap)?;
    LATEST_CAPTURE.set(1 + CAPTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    Ok(Capturing {
        context,
        finished: false,
    })
}

/// The latest capture this thread began, the one it records while [`is_capturing`] holds, which names what the capture
/// made for later replays.
pub fn capture_serial() -> u64 {
    #[cfg(feature = "vulkan")]
    return LATEST_CAPTURE.get();
    #[cfg(not(feature = "vulkan"))]
    0
}

/// Whether this thread's work on `device` is being captured rather than run.
pub fn is_capturing(device: &crate::Device) -> bool {
    #[cfg(feature = "vulkan")]
    if let crate::Device::Vulkan(vk) = device {
        return vk.context().capturing();
    }
    let _ = device;
    false
}

/// Writes each host (CPU) tensor's values into its Vulkan tensor (contiguous, same type and count), all from one staging
/// buffer and recorded together on this thread's stream, ordered after the work recorded before and before the work
/// after: a step's small inputs written into a capture's without an upload and a copy each.
pub fn write_from_host(writes: &[(&Tensor, &Tensor)]) -> Result<()> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::write_from_host(writes);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = writes;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Tensors' copies to the host, started together by [`read_to_host_later`].
pub struct HostReads(Vec<HostRead>);

enum HostRead {
    Ready(Tensor),
    #[cfg(feature = "vulkan")]
    Pending(inference_vulkan::PendingRead, crate::Shape, crate::DType),
}

impl HostReads {
    /// Waits for the copies (not for later work) and returns the tensors on the CPU, in the order given.
    pub fn finish(self) -> Result<Vec<Tensor>> {
        self.0
            .into_iter()
            .map(|read| match read {
                HostRead::Ready(t) => Ok(t),
                #[cfg(feature = "vulkan")]
                HostRead::Pending(read, shape, dtype) => {
                    let bytes = read.finish().map_err(crate::Error::wrap)?;
                    Tensor::from_raw_buffer(&bytes, dtype, shape.dims(), &crate::Device::Cpu)
                }
            })
            .collect()
    }
}

/// Starts copying `tensors` to the host as of what this thread recorded so far. On Vulkan the copies go out in one
/// submit and [`HostReads::finish`] (any thread) waits for them alone, so the device keeps running what is recorded
/// after; on other devices they are read now.
pub fn read_to_host_later(tensors: &[Tensor]) -> Result<HostReads> {
    #[cfg(feature = "vulkan")]
    let mut flush: Vec<std::sync::Arc<inference_vulkan::Context>> = Vec::new();
    let reads = tensors
        .iter()
        .map(|t| {
            #[cfg(feature = "vulkan")]
            if t.device().is_vulkan() {
                let (read, context) = crate::vulkan_backend::copy_later(t)?;
                if !flush.iter().any(|c| std::sync::Arc::ptr_eq(c, &context)) {
                    flush.push(context);
                }
                return Ok(HostRead::Pending(read, t.shape().clone(), t.dtype()));
            }
            t.to_device(&crate::Device::Cpu).map(HostRead::Ready)
        })
        .collect::<Result<Vec<_>>>()?;
    #[cfg(feature = "vulkan")]
    for context in flush {
        context.flush().map_err(crate::Error::wrap)?;
    }
    Ok(HostReads(reads))
}

/// A read of a u32 tensor's values started without waiting, see [`read_u32_later`].
pub struct PendingU32s(#[cfg(feature = "vulkan")] inference_vulkan::PendingRead);

impl PendingU32s {
    /// Waits for the read's copy (not for later work) and returns the values.
    pub fn finish(self) -> Result<Vec<u32>> {
        #[cfg(feature = "vulkan")]
        {
            let bytes = self.0.finish().map_err(crate::Error::wrap)?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect())
        }
        #[cfg(not(feature = "vulkan"))]
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Host memory that recorded work copies from once the host is ready: [`HostGate::wait_then_copy`] holds the copy (and
/// what is recorded after it) until the host [`HostGate::ring`]s, having written the payload. Work submitted before the
/// host has what it needs (a token not yet read back) then runs as soon as the host does, with no submit in between.
/// Each recorded wait takes one ring, and the device waits for it without end. The device may keep the payload's page
/// cached for the rest of a submission, so a gate is read at most once a submission (a flush between waits).
pub struct HostGate {
    #[cfg(feature = "vulkan")]
    inner: crate::vulkan_backend::HostGate,
}

impl HostGate {
    /// A gate on `device` with room for a `payload`-byte payload.
    pub fn new(device: &crate::Device, payload: usize) -> Result<Self> {
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::HostGate::new(device, payload).map(|inner| Self { inner });
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (device, payload);
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    /// Records, on this thread's stream, a copy of the payload into `dst` (contiguous) once the host rings.
    pub fn wait_then_copy(&self, dst: &Tensor) -> Result<()> {
        #[cfg(feature = "vulkan")]
        return self.inner.wait_then_copy(dst);
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = dst;
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    /// Writes the payload: only once the copy the last ring let go has run (it ran before what needed this one).
    pub fn write(&self, bytes: &[u8]) -> Result<()> {
        #[cfg(feature = "vulkan")]
        return self.inner.write(bytes);
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = bytes;
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    /// Lets the waiting copy go, with the payload written before.
    pub fn ring(&self) -> Result<()> {
        #[cfg(feature = "vulkan")]
        return self.inner.ring();
        #[cfg(not(feature = "vulkan"))]
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Starts reading `t`'s values (u32) as of what this thread recorded so far: the copy is submitted now, and
/// [`PendingU32s::finish`] waits for it alone, so work recorded after (a next decode step) keeps running.
pub fn read_u32_later(t: &Tensor) -> Result<PendingU32s> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::read_u32_later(t).map(PendingU32s);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = t;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Runs `capture` again after what this thread recorded before (the inputs it rewrote).
#[cfg(feature = "vulkan")]
pub fn replay(capture: &Capture) -> Result<()> {
    capture
        .context
        .replay(&capture.capture)
        .map_err(crate::Error::wrap)
}

/// Starts a new step of the Vulkan kit's profile (a decode step, a prompt chunk): the window prints its figures a step,
/// and `VULKAN_KIT_PROFILE_STEPS` writes each step's kernels.
#[cfg(feature = "vulkan")]
pub fn profile_step(label: impl FnOnce() -> String) {
    inference_vulkan::kit::profile_step(label)
}

/// Times host work under `label` until the guard drops, printed with the Vulkan kit's host phases
/// (`VULKAN_KIT_HOST_PHASES`).
#[cfg(feature = "vulkan")]
pub fn host_span(label: &'static str) -> inference_vulkan::kit::HostSpan {
    inference_vulkan::kit::host_span(label)
}

/// RAII guard for a Vulkan profiler decline scope (no-op unless built with `vulkan` and profiling).
pub struct DeclineScope {
    #[cfg(feature = "vulkan")]
    _inner: inference_vulkan::kit::DeclineScope,
}

/// Attributes dispatches recorded on this thread until the guard drops to `(op, reason)` in the Vulkan profile's
/// declines summary.
pub fn decline_scope(op: &'static str, reason: impl FnOnce() -> String) -> DeclineScope {
    #[cfg(feature = "vulkan")]
    {
        DeclineScope {
            _inner: inference_vulkan::kit::decline_scope(op, reason),
        }
    }
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (op, reason);
        DeclineScope {}
    }
}

/// RAII guard tagging host readbacks on this thread for the Vulkan profile's post-readback idle breakdown.
pub struct ReadbackSpan {
    #[cfg(feature = "vulkan")]
    _inner: inference_vulkan::kit::ReadbackSpan,
}

/// Names host readbacks executed on this thread until the guard drops (no-op unless built with `vulkan` and profiling).
pub fn readback_span(label: &'static str) -> ReadbackSpan {
    #[cfg(feature = "vulkan")]
    {
        ReadbackSpan {
            _inner: inference_vulkan::kit::readback_span(label),
        }
    }
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = label;
        ReadbackSpan {}
    }
}

/// RAII guard marking a sub-phase (`"verify"`, `"draft"`, `"sample"`, etc.) within the active Vulkan profile step.
pub struct PhaseScope {
    #[cfg(feature = "vulkan")]
    _inner: inference_vulkan::kit::PhaseScope,
}

/// Sets the active step sub-phase on this thread until the guard drops (no-op unless built with `vulkan` and profiling).
pub fn profile_phase(phase: &'static str) -> PhaseScope {
    #[cfg(feature = "vulkan")]
    {
        PhaseScope {
            _inner: inference_vulkan::kit::profile_phase(phase),
        }
    }
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = phase;
        PhaseScope {}
    }
}

/// `0..n` as u32 on `device`, made once per device and length: identity slots a kernel indexes by, which a step
/// would otherwise upload each time (and a captured step replay stale).
pub fn identity_u32(device: &crate::Device, n: usize) -> Result<Tensor> {
    // made inside a capture, it is the capture's own: written only when it replays, so not kept for other steps
    #[cfg(feature = "vulkan")]
    if let crate::Device::Vulkan(vk) = device
        && vk.context().capturing()
    {
        return inference_vulkan::constant_uploads(|| Tensor::arange(0u32, n as u32, device));
    }
    type Made = std::collections::HashMap<(crate::DeviceLocation, usize), Tensor>;
    static MADE: std::sync::OnceLock<std::sync::Mutex<Made>> = std::sync::OnceLock::new();
    let mut made = MADE
        .get_or_init(Default::default)
        .lock()
        .expect("identity slots poisoned");
    if let Some(t) = made.get(&(device.location(), n)) {
        return Ok(t.clone());
    }
    let t = Tensor::arange(0u32, n as u32, device)?;
    made.insert((device.location(), n), t.clone());
    Ok(t)
}

/// `seq` steps of Mamba's causal conv and SiLU: `x` `(batch, seq, channels)`, `weight` `(channels, kernel)`, `bias`
/// `(channels,)`, in the pool's dtype (f32 or bf16); the pool `(rows, channels, kernel)` shifts in place at the u32
/// `slots` rows.
pub fn ssm_conv_step(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    pool: &Tensor,
    slots: &Tensor,
) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::ssm_conv_step(x, weight, bias, pool, slots);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (x, weight, bias, pool, slots);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Attention over depth: each row's states, `blocks` f32 `(rows, n, width)` (none when `n` is 0) then `cur` `(rows,
/// width)`, unit-RMS normed (`eps`), scored against each of `queries` `(queries, width)` at `1 / sqrt(width)` and
/// softmaxed over the states; their weighted sum `(rows, queries, width)`. `None` where the kernel does not take the
/// shapes.
pub fn depth_mix(
    blocks: Option<&Tensor>,
    cur: &Tensor,
    queries: &Tensor,
    eps: f32,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::depth_mix(blocks, cur, queries, eps);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (blocks, cur, queries, eps);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// How [`row_norm`] rescales a row by its norm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RowNormMode {
    /// down to an L2 norm of at most `threshold` (unchanged below it), `eps` guarding a zero norm
    Clip { threshold: f32, eps: f32 },
    /// to a unit RMS
    Rms { eps: f32 },
}

/// Each last-axis row of f32 `x`, after an optional `scale` (row r takes row `r % scale_rows` of a `(scale_rows,
/// width)` table), rescaled by its norm as `mode` says; `None` where the device has no kernel for the layout.
pub fn row_norm(x: &Tensor, scale: Option<&Tensor>, mode: RowNormMode) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::row_norm(x, scale, mode);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (x, scale, mode);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// One decode step of a short causal conv with a residual on a conv-state pool, in place.
pub struct ShortConvStep<'a> {
    /// f32 `(batch, channels)`
    pub x: &'a Tensor,
    /// f32 `(channels, hist + 1)`, the last column the current input's
    pub weight: &'a Tensor,
    /// f32 `(batch, heads, hist + 1)` weights by lag (lag 0 the current input), each shared by a head's channels
    pub taps: Option<&'a Tensor>,
    /// f32 `(rows, pool_channels, hist)`: each row's last `hist` inputs, this conv's from `channel_off`
    pub pool: &'a Tensor,
    pub channel_off: usize,
    /// u32 `(batch,)`, the pool row of each batch row
    pub slots: &'a Tensor,
    pub scale: f32,
}

/// `(x + window . weight + taps) * scale`, `(batch, channels)`, shifting `x` into the pool.
pub fn short_conv_step(op: &ShortConvStep<'_>) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::short_conv_step(op);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = op;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Mamba-2's gated RMSNorm, as `mamba_gated_rmsnorm_cuda` computes it: `x` and `gate` `(.., width)`, `weight`
/// `(width,)`, all f32 or all bf16 (the output's dtype), groups of `group_size` along the last dimension.
pub fn gated_rmsnorm(
    x: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    eps: f32,
    group_size: usize,
) -> Result<Tensor> {
    gated_rmsnorm_in(x, gate, weight, eps, group_size, GatedNorm::Mamba2)
}

/// A GLU's activation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GluAct {
    Silu,
    Gelu,
    Relu,
    GeluErf,
    Sigmoid,
    /// `g tanh(a / g) sigmoid(a) * u tanh(b / u)`, SiLU with its linear factor and its up half softcapped
    SoftcapSilu {
        gate: f64,
        up: f64,
    },
    /// `silu(min(a, gate)) * clamp(b, -up, up)`
    ClampedSilu {
        gate: f64,
        up: f64,
    },
}

/// `act(a) * b` in one pass, `a` and `b` f32 of one shape; `None` where the device has no kernel for the layout.
pub fn glu(a: &Tensor, b: &Tensor, act: GluAct) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::glu(a, b, act);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (a, b, act);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Where a gated RMSNorm's gate goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatedNorm {
    /// the norm of `x * silu(gate)`, then the weight (Mamba-2)
    Mamba2,
    /// the norm of `x`, the weight, then `silu(gate)` (Gated DeltaNet)
    NormThenSilu,
    /// as `NormThenSilu` with `sigmoid(gate)`
    NormThenSigmoid,
}

/// `x` (f32, `(.., k)`) times a 16-bit `(n, k)` weight transposed, the sums f32: `(.., n)` f32. A few rows take the dot
/// kernels (bf16 or f16), more an f16 weight on the matrix cores; `None` for the rest.
pub fn linear_half_weight(x: &Tensor, weight: &Tensor) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::linear_half_weight(x, weight);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (x, weight);
        Ok(None)
    }
}

/// An AFQ weight (u32 words of `bits`-bit codes, `(.., rows, words)`) as `bias + code * scale` with a scale and bias
/// (`(.., rows, groups)`, f32, bf16 or f16) a `group` codes, `(.., rows, inner)` as `dtype` (f32, bf16 or f16) on the
/// device; `None` where the kernel does not take the shapes.
pub fn afq_dequantize(
    w_q: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    (group, bits): (usize, usize),
    dtype: crate::DType,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::afq_dequantize(w_q, scales, biases, (group, bits), dtype);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (w_q, scales, biases, group, bits, dtype);
        Ok(None)
    }
}

/// Quantizes `w` (`(.., rows, cols)`, f32, bf16 or f16) into AFQ `(w_q, scales, biases)` on Vulkan;
/// `None` where the kernel does not take the shape, offset, or dtype.
pub fn afq_quantize(
    w: &Tensor,
    group_size: usize,
    bits: usize,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::afq_quantize(w, group_size, bits);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (w, group_size, bits);
        Ok(None)
    }
}

/// Bitpacks HQQ codes on Vulkan (`1`, `2`, `3`, `4`, or `8` bits); `None` where unsupported.
pub fn hqq_bitpack(wq: &Tensor, bits: usize) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::hqq_bitpack(wq, bits);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (wq, bits);
        Ok(None)
    }
}

/// Quantizes `tensor` (`F32`, `F16`, or `BF16`, no imatrix) to a GGML [`QTensor`](crate::quantized::QTensor)
/// on Vulkan for `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4K`, `Q5K`, or `Q6K`; `None` where unsupported.
pub fn quantize_to_qtensor(
    tensor: &Tensor,
    dtype: crate::quantized::GgmlDType,
) -> Result<Option<crate::quantized::QTensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::quantize_to_qtensor(tensor, dtype);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (tensor, dtype);
        Ok(None)
    }
}

/// The widest block [`hadamard_blocks`] rotates.
pub const HADAMARD_MAX_BLOCK: usize = 4096;

/// How [`hadamard_blocks`] rotates a row: `heads` are the key heads and the value heads of each that a folded row groups
/// by key head, (1, 1) for none.
#[derive(Clone, Copy, Debug)]
pub struct HadamardBlocks {
    pub block: usize,
    pub heads: (usize, usize),
    pub unfold: bool,
}

/// `xs` (`F32`, `F16` or `BF16` on Vulkan) with each row through a signed block Hadamard rotation, in its own dtype.
pub fn hadamard_blocks(xs: &Tensor, signs: Option<&Tensor>, op: HadamardBlocks) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::hadamard_blocks(xs, signs, op);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (xs, signs, op);
        crate::bail!("a Vulkan rotation needs the `vulkan` feature")
    }
}

/// Quantizes `weight` (`[N, K]`, `K % 32 == 0`, `F32`/`F16`/`BF16`) into rows of GGUF MXFP4 blocks (U8)
/// on Vulkan; `None` where unsupported.
pub fn mxfp4_quantize(weight: &Tensor) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::mxfp4_quantize(weight);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = weight;
        Ok(None)
    }
}

/// A bitsandbytes weight's encoding, as [`bnb_dequantize`] reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BnbKind {
    Int8,
    Fp4,
    Nf4,
}

/// A bitsandbytes weight (u8: int8 codes into the f32 `code` map, or NF4/FP4 nibbles high first) times its f32
/// `absmax` (one a `blocksize` values), `shape` as `dtype` (f32, f16 or bf16) on the device; `None` where the kernel
/// does not take the shapes.
pub fn bnb_dequantize(
    weight: &Tensor,
    absmax: &Tensor,
    code: &Tensor,
    (kind, blocksize): (BnbKind, usize),
    shape: &crate::Shape,
    dtype: crate::DType,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::bnb_dequantize(
        weight,
        absmax,
        code,
        (kind, blocksize),
        shape,
        dtype,
    );
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (weight, absmax, code, kind, blocksize, shape, dtype);
        Ok(None)
    }
}

/// `(2r, c)` f32 codes (0 to 15) packed into `(r, c)` bytes, row i's codes in the high nibbles and row `r + i`'s in the
/// low, as HQQ keeps 4-bit codes; `None` where the kernel does not take the shapes.
pub fn pack_nibbles(codes: &Tensor) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::pack_nibbles(codes);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = codes;
        Ok(None)
    }
}

/// HQQ's `(r, c)` u8 codes (8-bit, or 4-bit packed as [`pack_nibbles`] packs them) as `(code - zero) * scale` with a
/// zero and scale a column, in the scales' dtype (f32, f16 or bf16) and rounded as the CPU's arithmetic in it;
/// `None` where the kernel does not take the shapes.
pub fn hqq_dequantize(
    codes: &Tensor,
    scales: &Tensor,
    zeros: &Tensor,
    bits: usize,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::hqq_dequantize(codes, scales, zeros, bits);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (codes, scales, zeros, bits);
        Ok(None)
    }
}

/// The activation rows [`fp8_mat_vec`] takes.
pub const FP8_MATVEC_MAX_ROWS: usize = 8;

/// `x` (f32, bf16 or f16, `(.., k)`, 1 to 8 rows) times an E4M3 `(n, k)` weight transposed, each `block` of it scaled
/// by its entry of the f32 `scales` grid (`(n / block[0], k / block[1])`, rounded up): the W8A16 matvec of FP8
/// checkpoint linears. `(.., n)` in x's dtype, or `None` where the kernel does not take the shapes.
pub fn fp8_mat_vec(
    x: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    block: [usize; 2],
) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::fp8_mat_vec(x, weight, scales, block);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (x, weight, scales, block);
        Ok(None)
    }
}

/// An E4M3 `(n, k)` weight times its `scales` grid (as [`fp8_mat_vec`]), as `dtype` (f32, f16 or bf16) on the device;
/// `None` where the kernel does not take the shapes.
pub fn fp8_dequantize(
    weight: &Tensor,
    scales: &Tensor,
    block: [usize; 2],
    dtype: crate::DType,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::fp8_dequantize(weight, scales, block, dtype);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (weight, scales, block, dtype);
        Ok(None)
    }
}

/// `(x + residual, rms_norm(x + residual) * weight)` in one dispatch, for a decode's few f32 rows on Vulkan; `None`
/// where the kernel does not take the shapes.
pub fn add_rms_norm(
    x: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::add_rms_norm(x, residual, None, None, weight, eps);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (x, residual, weight, eps);
        Ok(None)
    }
}

/// `(sum, rms_norm(sum) * weight)` with `sum = (residual + rms_norm(x) * pre_weight) * scale` (`scale` one value), in
/// one dispatch for a decode's few f32 rows on Vulkan; `None` where the kernel does not take the shapes.
pub fn residual_then_rms_norm(
    x: &Tensor,
    residual: &Tensor,
    (pre_weight, pre_eps): (&Tensor, f32),
    scale: Option<&Tensor>,
    (weight, eps): (&Tensor, f32),
) -> Result<Option<(Tensor, Tensor)>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::add_rms_norm(
        x,
        residual,
        Some((pre_weight, pre_eps)),
        scale,
        weight,
        eps,
    );
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (x, residual, pre_weight, pre_eps, scale, weight, eps);
        Ok(None)
    }
}

/// Per-head RMS norms of q, k and v `(batch, heads, seq, head_dim)` (each times its weight, at its eps), q and k then
/// rotated at `positions` (u32, one a token) with `(rows, rot)` cos/sin tables.
pub struct QkvNormRope<'a> {
    pub q: &'a Tensor,
    pub k: &'a Tensor,
    pub v: &'a Tensor,
    pub q_norm: (&'a Tensor, f32),
    pub k_norm: (&'a Tensor, f32),
    pub v_norm: (&'a Tensor, f32),
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
    pub positions: &'a Tensor,
    pub is_neox: bool,
}

/// [`QkvNormRope`] in one dispatch on Vulkan (contiguous f32); `None` where the kernel does not take the shapes.
pub fn qkv_norm_rope(op: &QkvNormRope<'_>) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::qkv_norm_rope(op);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = op;
        Ok(None)
    }
}

/// [`gated_rmsnorm`] with the gate where `order` puts it.
pub fn gated_rmsnorm_in(
    x: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    eps: f32,
    group_size: usize,
    order: GatedNorm,
) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::gated_rmsnorm(x, gate, weight, eps, group_size, order);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (x, gate, weight, eps, group_size, order);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// How MoE routing turns logits into scores, or the chosen experts into weights (where `Raw` weighs each by its score).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RouterFn {
    Raw,
    Softmax,
    Sigmoid,
}

/// Top-k routing of `(tokens, experts)` f32 or bf16 logits (f32 weights), as inference_nn's CPU router computes it.
pub struct Route<'a> {
    pub logits: &'a Tensor,
    /// added to the scores for choosing the experts, not for weighing them
    pub selection_bias: Option<&'a Tensor>,
    pub top_k: usize,
    pub score_fn: RouterFn,
    pub weight_fn: RouterFn,
    pub renormalize: bool,
    pub norm_min: f32,
    pub output_scale: f32,
    pub clip: Option<(f32, f32)>,
}

/// The routes' weights (f32) and expert ids (u32), each `(tokens, top_k)`.
pub fn moe_router(route: &Route<'_>) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::moe_router(route);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = route;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Writes `key` and `value` rows `(tokens, kv_heads, head_size)` into f32 vLLM-layout caches at the i64
/// `slot_mapping` (a negative slot skipped), in place.
pub fn paged_cache_write(
    key: &Tensor,
    value: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slot_mapping: &Tensor,
) -> Result<()> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::paged_cache_write(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
    );
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (key, value, key_cache, value_cache, slot_mapping);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// The rows a quantized cache holds for each `block_tables` row's sequence, end to end and rotated back: f32 keys and
/// values `(tokens, kv_heads, head_size)`, sequence s's from `starts[s]` to `starts[s + 1]`.
pub fn paged_gather_quant(
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_tables: &Tensor,
    starts: &Tensor,
    tokens: usize,
    head_size: usize,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::paged_gather_quant(
        key_cache,
        value_cache,
        block_tables,
        starts,
        tokens,
        head_size,
    );
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (
            key_cache,
            value_cache,
            block_tables,
            starts,
            tokens,
            head_size,
        );
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Fused attention: softmax(`scale` q k^T + `mask`) v over `q` `(batch, heads, positions, head_size)` and `k`, `v`
/// `(batch, kv_heads, keys, head_size)` of one float dtype (summed in f32), `mask` additive and broadcast from
/// `(positions, keys)`; `causal` lets the kernel skip keys past each position's diagonal, which the mask must hide as
/// well. `None` for a shape or mask the kernel does not take.
pub struct FlashAttn<'a> {
    pub q: &'a Tensor,
    pub k: &'a Tensor,
    pub v: &'a Tensor,
    pub mask: Option<&'a Tensor>,
    pub scale: f32,
    pub causal: bool,
    /// A sink score a query head (`heads`), a decode's only: one more score each head's softmax takes, with a zero value.
    pub sinks: Option<&'a Tensor>,
    /// A cap on each scaled score, `cap * tanh(s / cap)` (Gemma's attention softcap).
    pub softcap: Option<f32>,
}

pub fn flash_attn(op: &FlashAttn<'_>) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::flash_attn(op);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = op;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Prompt attention through the paged prompt kernels: `k` and `v` `(batch, kv_heads, keys, head_size)` are
/// written into a cache of their own (f16 where the device has matrix cores, whose kernels round to it anyway), and `q`
/// `(batch, heads, positions, head_size)` attends over it as a prompt's last `positions` rows, each row to its last
/// `window` keys where given, or to every key where `bidirectional`. These take the head sizes (to 512) and windows [`flash_attn`]'s kernels don't. `None`
/// for a shape they don't take.
pub struct PagedPromptAttn<'a> {
    pub q: &'a Tensor,
    pub k: &'a Tensor,
    pub v: &'a Tensor,
    pub scale: f32,
    pub window: Option<usize>,
    /// A sink score a query head (`heads`): one more score each head's softmax takes, with a zero value.
    pub sinks: Option<&'a Tensor>,
    /// A cap on each scaled score, `cap * tanh(s / cap)` (Gemma's attention softcap).
    pub softcap: Option<f32>,
    /// Every row attends to all keys (an encoder's attention), not just those through its own position.
    pub bidirectional: bool,
}

pub fn paged_prompt_attn(op: &PagedPromptAttn<'_>) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::paged_prompt_attn(op);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = op;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// The attention of a KV cache's last position over the cache read in place, with a relative bias of every head's own
/// and a sink.
pub struct BiasedDecode<'a> {
    /// f32 `(batch, heads, 1, head_size)`
    pub q: &'a Tensor,
    /// f32 `(batch, kv_heads, keys, head_size)` of one layout whose rows are contiguous (a cache's narrowed view)
    pub k: &'a Tensor,
    pub v: &'a Tensor,
    /// f32 `(batch, heads, extent + 1)`: the bias at distances `0..extent` (none past them), then the head's sink logit
    pub bias: &'a Tensor,
    /// keys this many or more back are hidden; 0 for none
    pub window: usize,
    pub scale: f32,
}

/// `None` where the kernel does not take the shapes or layouts.
pub fn biased_decode(op: &BiasedDecode<'_>) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::biased_decode(op);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = op;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Records this thread's work on `device` on `key`'s own stream (its own queue, beside other keys' work) until the
/// scope drops: `key` names one model, which shares nothing with the others but its loaded weights. Nothing on a device
/// with one stream, or another kind of device.
#[must_use]
pub struct StreamScope {
    #[cfg(feature = "vulkan")]
    _scope: Option<inference_vulkan::StreamScope>,
}

/// Records this thread's copies on `device`'s transfer queue until the scope drops, or on `fallback_key`'s stream
/// where it has none.
pub fn transfer_scope(device: &crate::Device, fallback_key: usize) -> StreamScope {
    #[cfg(feature = "vulkan")]
    return StreamScope {
        _scope: device
            .as_vulkan_device()
            .ok()
            .map(|d| d.context().transfer_scope(fallback_key)),
    };
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (device, fallback_key);
        StreamScope {}
    }
}

/// Submits what this thread's stream recorded on `device` without waiting for it.
pub fn flush(device: &crate::Device) -> Result<()> {
    #[cfg(feature = "vulkan")]
    return device
        .as_vulkan_device()?
        .context()
        .flush()
        .map_err(crate::vulkan_backend::vk_err);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = device;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

pub fn stream_scope(device: &crate::Device, key: usize) -> StreamScope {
    #[cfg(feature = "vulkan")]
    return StreamScope {
        _scope: device
            .as_vulkan_device()
            .ok()
            .map(|d| d.context().stream_scope(key)),
    };
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (device, key);
        StreamScope {}
    }
}

/// A Vulkan device the backend can open, as `vulkan:N` names it.
#[derive(Debug, Clone, PartialEq)]
pub struct VulkanDeviceInfo {
    pub ordinal: usize,
    pub name: String,
    /// `discrete`, `integrated`, `virtual` or `cpu`.
    pub kind: &'static str,
    pub memory_bytes: u64,
    pub vendor_id: u32,
}

/// The Vulkan devices the backend can open, in `vulkan:N` order (discrete GPUs first), read without opening one.
pub fn devices() -> Result<Vec<VulkanDeviceInfo>> {
    #[cfg(feature = "vulkan")]
    return inference_vulkan::devices()
        .map(|devices| {
            devices
                .into_iter()
                .map(|d| VulkanDeviceInfo {
                    ordinal: d.ordinal,
                    name: d.name,
                    kind: d.kind,
                    memory_bytes: d.memory_bytes,
                    vendor_id: d.vendor_id,
                })
                .collect()
        })
        .map_err(|err| crate::Error::Msg(err.to_string()));
    #[cfg(not(feature = "vulkan"))]
    Err(crate::Error::NotCompiledWithVulkanSupport)
}

/// Frees `device`'s idle pooled buffers where they are host RAM (an iGPU); nothing elsewhere.
pub fn release_idle_memory(device: &crate::Device) {
    #[cfg(feature = "vulkan")]
    if let crate::Device::Vulkan(device) = device {
        device.context().release_idle();
    }
    #[cfg(not(feature = "vulkan"))]
    let _ = device;
}

/// Attention with a relative-position term (Transformer-XL's, as the FastConformer's), a query head a key head:
/// score(i, j) = `q_content`_i . `k`_j + `q_position`_i . `positions`[pos_base - i + j], both query sets scaled
/// beforehand, softmax over the keys, times `v`. `q_content` and `q_position` are `(batch, heads, rows, head_size)`,
/// `k` and `v` `(batch, heads, keys, head_size)`, `positions` `(batch, heads, p_rows, head_size)`; the output is laid
/// out as the queries. On matrix cores, its inputs rounded to f16; `None` where the device or shape has no kernel.
pub struct RelPosAttn<'a> {
    pub q_content: &'a Tensor,
    pub q_position: &'a Tensor,
    pub k: &'a Tensor,
    pub v: &'a Tensor,
    pub positions: &'a Tensor,
    pub pos_base: usize,
}

pub fn rel_pos_attn(op: &RelPosAttn<'_>) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::rel_pos_attn(op);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = op;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// The packed top-[`RANKED_TOP_K`] of each row of `logits` `(rows, vocab)` (f32, bf16, or f16): `(rows, 2 K + 2)`,
/// the largest values sorted descending (ties to the lower index), their indices as floats, the softmax normalizer at
/// `1 / temperature` and the max over the temperature (CUDA's packed top-k layout).
pub fn ranked_top_k(logits: &Tensor, temperature: f64) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::ranked_top_k(logits, temperature);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (logits, temperature);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// An f32 copy of `logits` `(rows, vocab)` (f32, bf16, or f16) with the sampler's penalties applied through `entries`:
/// one a distinct token of a row, `[row << 1 | seen, token, generated count, bias bits]` (see the Vulkan `Penalize` op).
pub fn penalize(
    logits: &Tensor,
    entries: &[[u32; 4]],
    frequency: f32,
    presence: f32,
    repetition: f32,
) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::penalize(logits, entries, frequency, presence, repetition);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (logits, entries, frequency, presence, repetition);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Words a row of [`ranked_draw`]'s params holds: inverse temperature, top-k (0 for none), top-p and min-p (f32
/// bits), and the uniform the draw lands at.
pub const RANKED_DRAW_PARAM_WORDS: usize = 5;

/// A token drawn on the device from each row of [`ranked_top_k`]'s packed `(rows, 2K + 2)` rows under the u32
/// `(rows, RANKED_DRAW_PARAM_WORDS)` params: the support's `(rows, K)` u32 ids and f32 normalized probabilities (the
/// draw's distribution; a nucleus past K is cut there), and the `(rows,)` u32 tokens.
pub fn ranked_draw(packed: &Tensor, params: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::ranked_draw(packed, params);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (packed, params);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// The values a row of [`ranked_top_k`] holds.
pub const RANKED_TOP_K: usize = 128;

/// Multi-scale deformable attention (bilinear, zero-padded) over up to 4 spatial levels: `value (b, s, h, d)`,
/// `loc (b, q, h, l, p, 2)`, `attn (b, q, h, l, p)` -> `(b, q, h * d)` (f32, bf16, or f16).
pub fn ms_deform_attn(
    value: &Tensor,
    loc: &Tensor,
    attn: &Tensor,
    levels: &[(usize, usize)],
) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::ms_deform_attn(value, loc, attn, levels);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (value, loc, attn, levels);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// `(b, q, h * w)` mask logits -> `(b, q, 4)` f32 normalized cxcywh bounding box of each `> 0` region (zeros if empty).
pub fn mask_to_box(masks: &Tensor, h: usize, w: usize) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::mask_to_box(masks, h, w);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (masks, h, w);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// One query a sequence (`q` `(seqs, heads, head_size)`) against f32 vLLM-layout caches through u32 `block_tables`
/// `(seqs, max_blocks)` over u32 `context_lens`, softmax-scaled by `scale`.
/// One sequence's prompt rows `q` `(rows, heads, head_size)` over its `context` cached positions (the rows' own
/// included, last; row r causal over the first `context - rows + r + 1`) through `block_table` (its row, u32); the
/// output is laid out as `q`.
pub struct PagedPrefill<'a> {
    pub q: &'a Tensor,
    /// A sliding window: each row attends to its last `window` positions.
    pub window: Option<usize>,
    pub key_cache: &'a Tensor,
    pub value_cache: &'a Tensor,
    pub block_table: &'a Tensor,
    pub context: usize,
    pub scale: f32,
    /// Each row's kept positions as bits, u32 `(rows, words)` (QSA's selection, [`qsa_keep_bits`]): a row attends
    /// only to the positions it keeps.
    pub keep: Option<&'a Tensor>,
    /// A sink score a query head (`heads`): one more score each head's softmax takes, with a zero value.
    pub sinks: Option<&'a Tensor>,
    /// A cap on each scaled score, `cap * tanh(s / cap)` (Gemma's attention softcap).
    pub softcap: Option<f32>,
    /// Every row attends to all keys (an encoder's attention), not just those through its own position.
    pub bidirectional: bool,
}

/// Whether the paged attention kernels take `heads` query heads of `head_size` over `kv_heads` on `device`, in the f16
/// cache an unquantized load keeps.
pub fn takes_paged_heads(
    device: &crate::Device,
    heads: usize,
    kv_heads: usize,
    head_size: usize,
) -> Result<bool> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::takes_paged_heads(device, heads, kv_heads, head_size);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (device, heads, kv_heads, head_size);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

pub fn paged_prefill(op: &PagedPrefill<'_>) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::paged_prefill(op);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = op;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// QSA's gathered rows on the matrix cores: each row of `q` `(rows, heads, head_size)` attends to the first `kept[r]`
/// of its row of `cells` `(rows, width)` (u32 cache positions), read in place through its row of `block_tables`
/// `(rows, table_width)`. `None` where the device lacks the kernel or the shape is not one it takes.
pub struct QsaRows<'a> {
    pub q: &'a Tensor,
    pub key_cache: &'a Tensor,
    pub value_cache: &'a Tensor,
    pub block_tables: &'a Tensor,
    pub cells: &'a Tensor,
    pub kept: &'a Tensor,
    pub scale: f32,
}

/// Whether [`qsa_rows_attention`] runs over these caches of `head_size`-wide heads on their device.
pub fn takes_qsa_rows(key_cache: &Tensor, value_cache: &Tensor, head_size: usize) -> bool {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::takes_qsa_rows(key_cache, value_cache, head_size);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (key_cache, value_cache, head_size);
        false
    }
}

/// See [`QsaRows`]. One row of `block_tables` serves every row (a single sequence's slice of rows).
pub fn qsa_rows_attention(op: &QsaRows<'_>) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::qsa_rows_attention(op);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = op;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

pub struct PagedDecode<'a> {
    pub q: &'a Tensor,
    /// A sliding window: each sequence attends to its last `window` positions.
    pub window: Option<usize>,
    pub key_cache: &'a Tensor,
    pub value_cache: &'a Tensor,
    pub block_tables: &'a Tensor,
    pub context_lens: &'a Tensor,
    pub scale: f32,
    /// A sink score a query head (`heads`): one more score each head's softmax takes, with a zero value.
    pub sinks: Option<&'a Tensor>,
    /// A cap on each scaled score, `cap * tanh(s / cap)` (Gemma's attention softcap).
    pub softcap: Option<f32>,
}

/// A hyper-connection op, as CUDA's fused ones (Qwen3.8-Flash-Next's reads and writes of its residual streams).
#[derive(Clone, Copy, Debug)]
pub enum HyperOp {
    /// each `group`-wide slice of `a`'s `width`-wide rows RMS-normed (`eps`), times `b` (the `width` scales)
    GroupNorm {
        group: usize,
        width: usize,
        eps: f32,
    },
    /// the mean over `streams` of sigmoid(`a`) * `b`, both `(rows, streams * hidden)`, into `(rows, hidden)`
    Mix { streams: usize, hidden: usize },
    /// silu(`a` * scale)
    ScaledSilu { scale: f32 },
    /// 2 sigmoid(`a` * scale)
    InjectWeights { scale: f32 },
    /// `a` + `b`[row, h] * `c`[row, s] for `a` `(rows, streams * hidden)`, `b` `(rows, hidden)`, `c` `(rows, streams)`
    InjectAdd { streams: usize, hidden: usize },
    /// `a` + sigmoid(`c[row]`) * `b` for `a` and `b` `(rows, hidden)`, `c` `(rows)`: a MoE's gated shared expert
    GatedAdd { hidden: usize },
}

/// A MoE layer's route outputs summed by their routing weights: `ys` `(rows * k, hidden)` (a row's routes in order)
/// f32, or 16-bit in `dtype`, `weights` f32 `(rows, k)`, as `(rows, hidden)` f32 or 16-bit `dtype`.
pub fn moe_combine(ys: &Tensor, weights: &Tensor, dtype: crate::DType) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::moe_combine(ys, weights, dtype);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (ys, weights, dtype);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// A hyper-connection op over f32 or bf16 Vulkan tensors, all of `a`'s dtype (`a`, and `b`, `c` where the op reads
/// them; any tensor of that dtype otherwise).
pub fn hyper(op: HyperOp, a: &Tensor, b: &Tensor, c: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::hyper(op, a, b, c);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (op, a, b, c);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// A block's hyper-connection write-back fused with the next block's read norm, f32 or bf16: `streams + output[.., h] *
/// inject[.., s]` (the new streams, `(.., streams * hidden)`) and its RMS norm over each `hidden` slice times `scale`
/// (`streams * hidden`). None where the shapes don't fit the fused kernel.
pub fn hyper_inject_norm(
    streams: &Tensor,
    output: &Tensor,
    inject: &Tensor,
    scale: &Tensor,
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::hyper_inject_norm(streams, output, inject, scale, eps);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (streams, output, inject, scale, eps);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// QSA's kept cells (u32 `(rows, width)` positions, [`qsa_select_cells`]) as each row's bits over `n_kv` positions,
/// u32 `(rows, ceil(n_kv / 32))`: [`PagedPrefill::keep`]'s mask.
pub fn qsa_keep_bits(cells: &Tensor, n_kv: usize) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::qsa_keep_bits(cells, n_kv);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (cells, n_kv);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// QSA's indexer scores, f32 `(rows, pools)`: for each f32 query row of `q` `(rows, heads, d)` (`rows_per_seq` a
/// sequence) and each u32 pool cell of its sequence in `cells` `(seqs, pools)`, `scale` times the sum over heads of
/// relu(q_h . key), the key's halves read in place from 16-bit `keys` and `keys_hi` rows. `None` where the kernel
/// does not take the operands (more heads or wider rows than it holds, unaligned halves).
pub fn qsa_scores(
    q: &Tensor,
    (keys, keys_hi): (&Tensor, &Tensor),
    cells: &Tensor,
    rows_per_seq: usize,
    scale: f32,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::qsa_scores(q, (keys, keys_hi), cells, rows_per_seq, scale);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (q, keys, keys_hi, cells, rows_per_seq, scale);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// QSA's kept cells for each row of f32 `scores` `(rows, pools)` at its u32 position: the `k` best complete blocks of
/// `ratio` cells then the tail, as u32 positions into `width` slots a row (as `inference_nn`'s `qsa_select_cells`).
pub fn qsa_select_cells(
    scores: &Tensor,
    positions: &Tensor,
    (k, ratio, width): (usize, usize, usize),
) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::qsa_select_cells(scores, positions, (k, ratio, width));
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (scores, positions, k, ratio, width);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Copies `src`'s rows into the rows of `dst` (dim 0, contiguous, written in place) that the u32 `indices` name, on the
/// device: a recurrent cache's per-sequence state written to its slots without reading the slots back.
pub fn copy_rows(src: &Tensor, dst: &Tensor, indices: &Tensor) -> Result<()> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::copy_rows(src, dst, indices);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (src, dst, indices);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// A QSA decode step's plan from a u32 `(rows, blocks)` block table and `(rows,)` context lengths, on the device (see
/// `inference_nn`'s `qsa_decode_plan`): `(rows, ratio + 2 + pools)` u32s.
pub fn qsa_decode_plan(
    table: &Tensor,
    context_lens: &Tensor,
    (block_size, ratio, k, pools): (usize, usize, usize, usize),
) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::qsa_decode_plan(
        table,
        context_lens,
        (block_size, ratio, k, pools),
    );
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (table, context_lens, block_size, ratio, k, pools);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Whether `t` lives in host RAM a discrete Vulkan device reads over the bus (a host K/V); false off Vulkan.
pub fn in_host_memory(t: &Tensor) -> bool {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::in_host_memory(t);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = t;
        false
    }
}

/// The dim-0 `pages` (u32) of a contiguous Vulkan `cache`, any dtype, copied whole into device memory in their order:
/// a host K/V's pages staged for an attention that reads them many times.
pub fn gather_pages(cache: &Tensor, pages: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::gather_pages(cache, pages);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (cache, pages);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// A host K/V layer's cache of QSA's kept blocks in device memory (Vulkan): each slot four consecutive cells of K and
/// of V, in 16-way sets, least recently kept out first, so a decode step's kept cells cross the bus only when an
/// earlier step did not keep their block.
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
pub struct QsaBlockSlots {
    pub(crate) k: Tensor,
    pub(crate) v: Tensor,
    pub(crate) owner: Tensor,
    pub(crate) stamp: Tensor,
    pub(crate) clock: Tensor,
    pub(crate) sets: usize,
}

impl QsaBlockSlots {
    /// `slots` slots (a power of two sets of 16) for a layer's paged K and V caches.
    pub fn new(key_cache: &Tensor, value_cache: &Tensor, slots: usize) -> Result<Self> {
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::qsa_block_slots(key_cache, value_cache, slots);
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (key_cache, value_cache, slots);
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    /// As [`qsa_gather_cells`] for the layer's K and V caches, through this cache; `kept` is each row's real cell
    /// count, past which a row's cells are padding the cache leaves alone.
    pub fn gather(
        &self,
        caches: (&Tensor, &Tensor),
        table: &Tensor,
        cells: &Tensor,
        kept: &Tensor,
        blocks_per_row: usize,
    ) -> Result<(Tensor, Tensor)> {
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::qsa_gather_cells_cached(
            caches,
            table,
            cells,
            kept,
            blocks_per_row,
            self,
        );
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (caches, table, cells, kept, blocks_per_row);
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    /// After cells were written at i64 `slot_mapping`: the blocks holding them drop out.
    pub fn invalidate(&self, slot_mapping: &Tensor) -> Result<()> {
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::qsa_cache_invalidate(self, slot_mapping);
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = slot_mapping;
            Err(crate::Error::NotCompiledWithVulkanSupport)
        }
    }

    /// Every block dropped, after pages were written whole.
    pub fn clear(&self) -> Result<()> {
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::qsa_cache_clear(self);
        #[cfg(not(feature = "vulkan"))]
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Each row's `cells` (u32 `(rows, width)`) copied out of a paged Vulkan cache, any of its layouts, through the row's
/// u32 `table` row, into `blocks_per_row` pages a row of a compact cache of the same layout: row `r`'s cells fill pages
/// `r * blocks_per_row..`, and the slots past its cells repeat its first one.
pub fn qsa_gather_cells(
    cache: &Tensor,
    table: &Tensor,
    cells: &Tensor,
    blocks_per_row: usize,
) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::qsa_gather_cells(cache, table, cells, blocks_per_row);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (cache, table, cells, blocks_per_row);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

pub fn paged_decode(op: &PagedDecode<'_>) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::paged_decode(op);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = op;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Indices of nonzero elements of a contiguous Vulkan tensor as a `(count, rank)` `U32` tensor.
pub fn nonzero(t: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::nonzero(t);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = t;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Forward inputs for Vulkan 3D Gaussian splatting rasterization.
pub struct GsplatFrame<'a> {
    pub means: &'a Tensor,
    pub quats: &'a Tensor,
    pub log_scales: &'a Tensor,
    pub logit_opacities: &'a Tensor,
    pub sh0: &'a Tensor,
    pub gate: Option<&'a Tensor>,
    pub viewmat: [f32; 16],
    pub k: [f32; 9],
    pub width: usize,
    pub height: usize,
    pub eps2d: f32,
    pub antialiased: bool,
    pub near_plane: f32,
    pub far_plane: f32,
    pub radius_clip: f32,
    pub tile_size: usize,
}

/// Forward outputs and saved intermediates of a Vulkan 3DGS render.
pub struct GsplatRender {
    pub image: Tensor,
    pub alpha: Tensor,
    pub radii: Tensor,
    pub means2d: Tensor,
    pub depths: Tensor,
    pub conics: Tensor,
    pub compensations: Tensor,
    pub opacities: Tensor,
    pub colors: Tensor,
    pub offsets: Tensor,
    pub flatten_ids: Tensor,
    pub last_ids: Tensor,
    pub n_isects: usize,
}

/// Gradients produced by [`gsplat_render_backward`].
pub struct GsplatGrads {
    pub means: Tensor,
    pub quats: Tensor,
    pub log_scales: Tensor,
    pub logit_opacities: Tensor,
    pub sh0: Tensor,
    pub gate: Option<Tensor>,
    pub means2d: Tensor,
    pub means2d_abs: Option<Tensor>,
}

/// Forward 3D Gaussian splatting render on Vulkan.
pub fn gsplat_render(frame: &GsplatFrame<'_>) -> Result<GsplatRender> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::gsplat_render(frame);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = frame;
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// Backward 3D Gaussian splatting pass on Vulkan.
pub fn gsplat_render_backward(
    frame: &GsplatFrame<'_>,
    render: &GsplatRender,
    v_image: &Tensor,
    v_alpha: &Tensor,
    abs_grad: bool,
) -> Result<GsplatGrads> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::gsplat_render_backward(
        frame, render, v_image, v_alpha, abs_grad,
    );
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (frame, render, v_image, v_alpha, abs_grad);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// In-place DefaultStrategy densification statistics update on Vulkan.
pub fn gsplat_densify_stats(
    v_means2d: &Tensor,
    radii: &Tensor,
    width: usize,
    height: usize,
    grad2d: &Tensor,
    count: &Tensor,
    max_radii: &Tensor,
) -> Result<()> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::gsplat_densify_stats(
        v_means2d, radii, width, height, grad2d, count, max_radii,
    );
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (v_means2d, radii, width, height, grad2d, count, max_radii);
        Err(crate::Error::NotCompiledWithVulkanSupport)
    }
}

/// FV510 / Neutrino-2 input rotation on Vulkan (`[num_rows, in_features]` -> `[num_rows, had_size * q_size]`).
#[allow(clippy::too_many_arguments)]
pub fn fv510_rotate_f32(
    src: &Tensor,
    signs: &Tensor,
    q_mat: &Tensor,
    num_rows: usize,
    in_features: usize,
    had_size: usize,
    q_size: usize,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::fv510_rotate_f32(
        src,
        signs,
        q_mat,
        num_rows,
        in_features,
        had_size,
        q_size,
    );
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (src, signs, q_mat, num_rows, in_features, had_size, q_size);
        Ok(None)
    }
}

/// FV510 TB trellis GEMV on Vulkan (`[num_rows, in_padded]` -> `[num_rows, rows]` in F32).
#[allow(clippy::too_many_arguments)]
pub fn fv510_tb_gemv_f32(
    x_rot: &Tensor,
    tiles: &Tensor,
    alphas: &Tensor,
    lut: &Tensor,
    num_rows: usize,
    rows: usize,
    in_padded: usize,
    rate: u8,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::fv510_tb_gemv_f32(
        x_rot, tiles, alphas, lut, num_rows, rows, in_padded, rate,
    );
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (x_rot, tiles, alphas, lut, num_rows, rows, in_padded, rate);
        Ok(None)
    }
}

/// FV510 TB -> F32 weight dequantization on Vulkan (`[rows, in_padded]`).
#[allow(clippy::too_many_arguments)]
pub fn fv510_tb_dequant_f32(
    tiles: &Tensor,
    alphas: &Tensor,
    lut: &Tensor,
    rows: usize,
    in_padded: usize,
    rate: u8,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::fv510_tb_dequant_f32(tiles, alphas, lut, rows, in_padded, rate);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (tiles, alphas, lut, rows, in_padded, rate);
        Ok(None)
    }
}

/// FV510 TB 3D MoE gather GEMV / grouped prefill GEMM on Vulkan (`[total_pairs, out_features]` in F32).
#[allow(clippy::too_many_arguments)]
pub fn fv510_tb_gather_gemv_f32(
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
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::fv510_tb_gather_gemv_f32(
        x_rot,
        indices,
        tiles,
        rates,
        expert_offsets,
        alphas,
        lut,
        bias,
        total_pairs,
        num_experts,
        out_features,
        in_padded,
        topk,
        x_has_topk,
    );
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (
            x_rot,
            indices,
            tiles,
            rates,
            expert_offsets,
            alphas,
            lut,
            bias,
            total_pairs,
            num_experts,
            out_features,
            in_padded,
            topk,
            x_has_topk,
        );
        Ok(None)
    }
}

/// Neutrino-2 3/4/5-bit NF GEMV on Vulkan (`[num_rows, rows]` in F32).
#[allow(clippy::too_many_arguments)]
pub fn neutrino_nf_gemv_f32(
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
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::neutrino_nf_gemv_f32(
        x_rot, nf_data, nf_table, num_rows, rows, cols, groups, stride, group_size, bits,
    );
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (
            x_rot, nf_data, nf_table, num_rows, rows, cols, groups, stride, group_size, bits,
        );
        Ok(None)
    }
}

/// Neutrino-2 3/4/5-bit NF -> F32 weight dequantization on Vulkan (`[rows, cols]`).
#[allow(clippy::too_many_arguments)]
pub fn neutrino_nf_dequant_f32(
    nf_data: &Tensor,
    nf_table: &Tensor,
    rows: usize,
    cols: usize,
    groups: usize,
    stride: usize,
    group_size: usize,
    bits: usize,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::neutrino_nf_dequant_f32(
        nf_data, nf_table, rows, cols, groups, stride, group_size, bits,
    );
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (
            nf_data, nf_table, rows, cols, groups, stride, group_size, bits,
        );
        Ok(None)
    }
}

/// Neutrino-2 tiered LM head gather on Vulkan (`[num_rows, vocab]` in F32).
#[allow(clippy::too_many_arguments)]
pub fn neutrino_head_gather_f32(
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
    #[cfg(feature = "vulkan")]
    return crate::vulkan_backend::neutrino_head_gather_f32(
        y4, y3, y_tail, y_rest, nf_pos, num_rows, vocab, n4, n3, n_tail, n_rest,
    );
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (
            y4, y3, y_tail, y_rest, nf_pos, num_rows, vocab, n4, n3, n_tail, n_rest,
        );
        Ok(None)
    }
}

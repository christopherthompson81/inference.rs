use candle_metal_kernels::source::Source;
use inference_tensor::quantized::GgmlDType;

use super::*;

// Routes a tile takes, words a tile's entry takes and weight rows a threadgroup covers (GE_* in gguf_experts.metal)
const TILE_ROUTES: usize = 32;
const TILE_WORDS: usize = 3;
const MM_ROWS: usize = 64;
const MM_THREADS: usize = 128;
// both operands' 32-column step, and after it the products
const MM_THREADGROUP_BYTES: usize = 8192;
const THREADGROUP_MEMORY_ALIGN: usize = 16;

/// A stack of `experts` matrices of `rows` rows, `row_bytes` apart, as its GGUF blocks on Metal.
pub struct GgufExperts<'a> {
    pub ty: GgmlDType,
    pub blocks: &'a Buffer,
    pub experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
}

/// `per_token` u32 expert ids for each of `tokens`, and the f32 rows they read: `xs_per_token` a token, 1 or one a route.
/// Offsets are in bytes.
pub struct GgufExpertRoutes<'a> {
    pub x: (&'a Buffer, usize),
    pub xs_per_token: usize,
    pub ids: (&'a Buffer, usize),
    pub tokens: usize,
    pub per_token: usize,
}

impl GgufExpertRoutes<'_> {
    fn count(&self) -> usize {
        self.tokens * self.per_token
    }
}

fn mm_kernel(ty: GgmlDType) -> Option<&'static str> {
    Some(match ty {
        GgmlDType::Q4_0 => "gguf_experts_mm_q4_0",
        GgmlDType::Q4_1 => "gguf_experts_mm_q4_1",
        GgmlDType::Q5_0 => "gguf_experts_mm_q5_0",
        GgmlDType::Q5_1 => "gguf_experts_mm_q5_1",
        GgmlDType::Q8_0 => "gguf_experts_mm_q8_0",
        GgmlDType::Q2K => "gguf_experts_mm_q2_k",
        GgmlDType::Q3K => "gguf_experts_mm_q3_k",
        GgmlDType::Q4K => "gguf_experts_mm_q4_k",
        GgmlDType::Q5K => "gguf_experts_mm_q5_k",
        GgmlDType::Q6K => "gguf_experts_mm_q6_k",
        GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 | GgmlDType::Q8_1 | GgmlDType::Q8K => {
            return None;
        }
    })
}

// candle's matvec kernel over indexed experts, and the rows and threads of its threadgroup
fn mv_kernel(ty: GgmlDType) -> Option<(&'static str, usize, usize)> {
    Some(match ty {
        GgmlDType::Q4_0 => ("kernel_mul_mv_id_q4_0_f32", 8, 64),
        GgmlDType::Q4_1 => ("kernel_mul_mv_id_q4_1_f32", 8, 64),
        GgmlDType::Q5_0 => ("kernel_mul_mv_id_q5_0_f32", 8, 64),
        GgmlDType::Q5_1 => ("kernel_mul_mv_id_q5_1_f32", 8, 64),
        GgmlDType::Q8_0 => ("kernel_mul_mv_id_q8_0_f32", 8, 64),
        GgmlDType::Q2K => ("kernel_mul_mv_id_q2_K_f32", 8, 64),
        GgmlDType::Q3K => ("kernel_mul_mv_id_q3_K_f32", 4, 64),
        GgmlDType::Q4K => ("kernel_mul_mv_id_q4_K_f32", 4, 32),
        GgmlDType::Q5K => ("kernel_mul_mv_id_q5_K_f32", 4, 64),
        GgmlDType::Q6K => ("kernel_mul_mv_id_q6_K_f32", 2, 64),
        GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 | GgmlDType::Q8_1 | GgmlDType::Q8K => {
            return None;
        }
    })
}

/// Whether the expert kernels decode `ty`.
pub fn supports_gguf_experts(ty: GgmlDType) -> bool {
    mm_kernel(ty).is_some()
}

/// Whether [`call_gguf_experts_mv`] takes `rows` rows of `ty`: its threadgroups write whole groups of rows.
pub fn supports_gguf_experts_mv(ty: GgmlDType, rows: usize) -> bool {
    mv_kernel(ty).is_some_and(|(_, group, _)| rows.is_multiple_of(group))
}

fn unsupported(ty: GgmlDType) -> MetalKernelError {
    MetalKernelError::LoadFunctionError(format!("{ty:?} experts have no Metal kernel"))
}

/// Each route's product with its expert, `(routes, rows)` f32, a matvec a route.
pub fn call_gguf_experts_mv(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &candle_metal_kernels::Kernels,
    w: &GgufExperts,
    routes: &GgufExpertRoutes,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let (name, group_rows, threads) = mv_kernel(w.ty).ok_or_else(|| unsupported(w.ty))?;
    let pipeline = kernels
        .load_pipeline(device, Source::Quantized, name)
        .map_err(|e| MetalKernelError::FailedToCreatePipeline(e.to_string()))?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    let f32_bytes = DType::F32.size_in_bytes();
    let x_row_bytes = w.cols * f32_bytes;
    set_params!(
        encoder,
        (
            w.blocks,
            routes.x,
            Output::new(output),
            routes.ids,
            routes.per_token as i64,
            routes.tokens as i64,
            (routes.per_token * DType::U32.size_in_bytes()) as u64,
            w.cols as i64,
            w.rows as i64,
            w.experts as i64,
            0u64,
            w.row_bytes as u64,
            (w.rows * w.row_bytes) as u64,
            w.cols as i64,
            routes.xs_per_token as i64,
            routes.tokens as i64,
            1i64,
            f32_bytes as u64,
            x_row_bytes as u64,
            (routes.xs_per_token * x_row_bytes) as u64,
            w.rows as i64,
            routes.per_token as i64,
            (w.rows * f32_bytes) as u64
        )
    );
    encoder.set_threadgroup_memory_length(0, THREADGROUP_MEMORY_ALIGN);
    encoder.dispatch_thread_groups(
        MTLSize {
            width: w.rows.div_ceil(group_rows),
            height: 1,
            depth: routes.count(),
        },
        MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// The u32s [`call_gguf_experts_mm`] takes for the sorted routes and for their tiles.
pub fn gguf_expert_tile_sizes(experts: usize, routes: usize) -> (usize, usize) {
    (routes, 1 + TILE_WORDS * max_tiles(experts, routes))
}

fn one(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

// every expert's last tile can be a partial one
pub(super) fn max_tiles(experts: usize, routes: usize) -> usize {
    (routes / TILE_ROUTES + experts).min(routes)
}

/// Whether one threadgroup has a thread and a counter for each of `experts`, as [`call_gguf_experts_mm`] needs.
pub fn supports_gguf_experts_mm(
    device: &Device,
    kernels: &Kernels,
    experts: usize,
) -> Result<bool, MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, "gguf_experts_tiles")?;
    Ok(experts <= pipeline.max_total_threads_per_threadgroup())
}

/// Writes `ids`' routes into `sorted` by expert, and their tiles into `tiles`, as [`call_gguf_experts_mm`] reads them.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_expert_tiles(
    device: &Device,
    encoder: &ComputeCommandEncoderRef,
    kernels: &Kernels,
    ids: (&Buffer, usize),
    routes: usize,
    experts: usize,
    sorted: &Buffer,
    tiles: &Buffer,
) -> Result<(), MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, "gguf_experts_tiles")?;
    encoder.set_compute_pipeline_state(&pipeline);
    set_params!(
        encoder,
        (
            ids,
            Output::new(sorted),
            Output::new(tiles),
            routes as u32,
            experts as u32
        )
    );
    let counters = experts * DType::U32.size_in_bytes();
    encoder.set_threadgroup_memory_length(0, counters.next_multiple_of(THREADGROUP_MEMORY_ALIGN));
    encoder.dispatch_thread_groups(one(1), one(experts));
    Ok(())
}

/// As [`call_gguf_experts_mv`], the routes grouped by expert so that up to [`TILE_ROUTES`] share a decoded weight.
/// `sorted` and `tiles` are scratch of [`gguf_expert_tile_sizes`].
#[allow(clippy::too_many_arguments)]
pub fn call_gguf_experts_mm(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    w: &GgufExperts,
    routes: &GgufExpertRoutes,
    sorted: &Buffer,
    tiles: &Buffer,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let name = mm_kernel(w.ty).ok_or_else(|| unsupported(w.ty))?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encode_expert_tiles(
        device,
        encoder,
        kernels,
        routes.ids,
        routes.count(),
        w.experts,
        sorted,
        tiles,
    )?;

    let pipeline = kernels.load_pipeline(device, name)?;
    encoder.set_compute_pipeline_state(&pipeline);
    let dims = [
        w.rows as u32,
        w.cols as u32,
        w.row_bytes as u32,
        (routes.per_token / routes.xs_per_token) as u32,
    ];
    set_params!(
        encoder,
        (
            w.blocks,
            routes.x,
            Output::new(output),
            sorted,
            tiles,
            dims.as_slice()
        )
    );
    encoder.set_threadgroup_memory_length(0, MM_THREADGROUP_BYTES);
    encoder.dispatch_thread_groups(
        MTLSize {
            width: max_tiles(w.experts, routes.count()),
            height: w.rows.div_ceil(MM_ROWS),
            depth: 1,
        },
        one(MM_THREADS),
    );
    Ok(())
}

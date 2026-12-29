use candle_metal_kernels::metal::{Buffer, ComputeCommandEncoder, ConstantValues, Device, Value};
use objc2_metal::MTLSize;

use super::{
    FC_KV_BITS, FC_KV_BLOCK_SIZE, FC_KV_HEAD_SIZE, FC_KV_K_BITS, FC_KV_V_BITS, FC_USE_ALIBI,
    FC_USE_SINKS, FC_USE_SOFTCAP, Kernels, MetalKernelError, PagedAttentionDType,
};

// the KV_* constants of kernels/metal/quant_cache.metal
const GROUP: usize = 32;
const CHUNK: usize = 16;
const MAX_SIMDGROUPS: usize = 8;
const MAX_HEADS: usize = 4;
pub const PARTITION: usize = 512;
pub const MAX_HEAD_SIZE: usize = 512;

/// A buffer from a byte offset on.
#[derive(Clone, Copy)]
pub struct At<'a>(pub &'a Buffer, pub usize);

/// The row shape a pipeline is specialized for.
#[derive(Clone, Copy)]
pub struct RowShape {
    pub head_size: u16,
    pub block_size: u16,
}

impl RowShape {
    fn constants(self, mut more: Vec<(usize, Value)>) -> Option<ConstantValues> {
        more.push((FC_KV_HEAD_SIZE, Value::U16(self.head_size)));
        more.push((FC_KV_BLOCK_SIZE, Value::U16(self.block_size)));
        Some(ConstantValues::new(more))
    }

    // a simdgroup a group of the row's values
    fn row_threads(self) -> MTLSize {
        let simdgroups = (usize::from(self.head_size) / GROUP).min(MAX_SIMDGROUPS);
        size(simdgroups * GROUP, 1, 1)
    }
}

#[repr(C)]
pub struct RowsArgs {
    pub kv_heads: i32,
    pub src_stride: i32,
    pub num_seqs: i32,
    pub table_stride: i32,
}

#[repr(C)]
pub struct AttentionArgs {
    pub kv_heads: i32,
    pub heads: i32,
    pub table_stride: i32,
    pub partitions: i32,
    pub scale: f32,
    pub softcap: f32,
}

fn size(width: usize, height: usize, depth: usize) -> MTLSize {
    MTLSize {
        width,
        height,
        depth,
    }
}

pub struct Write<'a> {
    pub rows: At<'a>,
    pub cache: At<'a>,
    pub slots: At<'a>,
    pub ty: PagedAttentionDType,
    pub bits: u16,
    pub tokens: usize,
    pub args: RowsArgs,
}

pub fn call_write(
    device: &Device,
    encoder: &ComputeCommandEncoder,
    shape: RowShape,
    call: &Write<'_>,
) -> Result<(), MetalKernelError> {
    let name = format!("kv_quant_write_{}", call.ty.to_repr());
    let constants = shape.constants(vec![(FC_KV_BITS, Value::U16(call.bits))]);
    let pipeline = Kernels::shared().load_pipeline_with_constants(device, name, constants)?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(call.rows.0), call.rows.1);
    encoder.set_output_buffer(1, Some(call.cache.0), call.cache.1);
    encoder.set_input_buffer(2, Some(call.slots.0), call.slots.1);
    encoder.set_bytes(3, &call.args);
    let groups = size(call.args.kv_heads as usize, call.tokens, 1);
    encoder.dispatch_thread_groups(groups, shape.row_threads());
    Ok(())
}

pub struct Gather<'a> {
    pub cache: At<'a>,
    pub out: At<'a>,
    pub block_table: At<'a>,
    pub cu_seq_lens: At<'a>,
    pub ty: PagedAttentionDType,
    pub bits: u16,
    pub tokens: usize,
    pub args: RowsArgs,
}

pub fn call_gather(
    device: &Device,
    encoder: &ComputeCommandEncoder,
    shape: RowShape,
    call: &Gather<'_>,
) -> Result<(), MetalKernelError> {
    let name = format!("kv_quant_gather_{}", call.ty.to_repr());
    let constants = shape.constants(vec![(FC_KV_BITS, Value::U16(call.bits))]);
    let pipeline = Kernels::shared().load_pipeline_with_constants(device, name, constants)?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(call.cache.0), call.cache.1);
    encoder.set_output_buffer(1, Some(call.out.0), call.out.1);
    encoder.set_input_buffer(2, Some(call.block_table.0), call.block_table.1);
    encoder.set_input_buffer(3, Some(call.cu_seq_lens.0), call.cu_seq_lens.1);
    encoder.set_bytes(4, &call.args);
    let groups = size(call.args.kv_heads as usize, call.tokens, 1);
    encoder.dispatch_thread_groups(groups, shape.row_threads());
    Ok(())
}

pub struct Attention<'a> {
    pub q: At<'a>,
    pub key_cache: At<'a>,
    pub value_cache: At<'a>,
    pub block_tables: At<'a>,
    pub context_lens: At<'a>,
    pub alibi_slopes: Option<At<'a>>,
    pub sinks: Option<At<'a>>,
    /// Scratch of `[seqs, heads, partitions, head size]` f32 and `[seqs, heads, partitions, 2]` f32.
    pub partials: &'a Buffer,
    pub stats: &'a Buffer,
    pub out: &'a Buffer,
    pub ty: PagedAttentionDType,
    pub k_bits: u16,
    pub v_bits: u16,
    pub num_seqs: usize,
    pub use_softcap: bool,
    pub args: AttentionArgs,
}

pub fn call_attention(
    device: &Device,
    encoder: &ComputeCommandEncoder,
    shape: RowShape,
    call: &Attention<'_>,
) -> Result<(), MetalKernelError> {
    let kernels = Kernels::shared();
    let (heads, kv_heads) = (call.args.heads as usize, call.args.kv_heads as usize);
    let head_size = usize::from(shape.head_size);
    let group = heads / kv_heads;
    let at_once = group.min(MAX_HEADS);

    let name = format!("kv_quant_attention_{}_h{at_once}", call.ty.to_repr());
    let constants = shape.constants(vec![
        (FC_KV_K_BITS, Value::U16(call.k_bits)),
        (FC_KV_V_BITS, Value::U16(call.v_bits)),
        (FC_USE_ALIBI, Value::Bool(call.alibi_slopes.is_some())),
        (FC_USE_SOFTCAP, Value::Bool(call.use_softcap)),
    ]);
    let pipeline = kernels.load_pipeline_with_constants(device, name, constants)?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_output_buffer(0, Some(call.partials), 0);
    encoder.set_output_buffer(1, Some(call.stats), 0);
    encoder.set_input_buffer(2, Some(call.q.0), call.q.1);
    encoder.set_input_buffer(3, Some(call.key_cache.0), call.key_cache.1);
    encoder.set_input_buffer(4, Some(call.value_cache.0), call.value_cache.1);
    encoder.set_input_buffer(5, Some(call.block_tables.0), call.block_tables.1);
    encoder.set_input_buffer(6, Some(call.context_lens.0), call.context_lens.1);
    encoder.set_bytes(7, &call.args);
    if let Some(slopes) = call.alibi_slopes {
        encoder.set_input_buffer(8, Some(slopes.0), slopes.1);
    }
    // a float3 takes a float4's room
    let query_bytes = at_once.next_power_of_two() * size_of::<f32>();
    encoder.set_threadgroup_memory_length(0, head_size * query_bytes);
    // each simdgroup sums whole chunks of the values
    let simdgroups = if (head_size / CHUNK).is_multiple_of(MAX_SIMDGROUPS) {
        MAX_SIMDGROUPS
    } else {
        MAX_SIMDGROUPS / 2
    };
    let groups = size(
        kv_heads * group.div_ceil(at_once),
        call.num_seqs,
        call.args.partitions as usize,
    );
    // a pipeline of many registers may take fewer threads
    let threads = (simdgroups * GROUP).min(pipeline.max_total_threads_per_threadgroup());
    encoder.dispatch_thread_groups(groups, size(threads, 1, 1));

    let name = format!("kv_quant_attention_reduce_{}", call.ty.to_repr());
    let constants = shape.constants(vec![
        (FC_KV_V_BITS, Value::U16(call.v_bits)),
        (FC_USE_SINKS, Value::Bool(call.sinks.is_some())),
    ]);
    let pipeline = kernels.load_pipeline_with_constants(device, name, constants)?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(call.partials), 0);
    encoder.set_input_buffer(1, Some(call.stats), 0);
    encoder.set_output_buffer(2, Some(call.out), 0);
    encoder.set_input_buffer(3, Some(call.context_lens.0), call.context_lens.1);
    encoder.set_bytes(4, &call.args);
    if let Some(sinks) = call.sinks {
        encoder.set_input_buffer(5, Some(sinks.0), sinks.1);
    }
    encoder.dispatch_thread_groups(size(heads, call.num_seqs, 1), shape.row_threads());
    Ok(())
}

use candle_metal_kernels::metal::{Buffer, ComputeCommandEncoder, Device, Value};

use super::utils::{At, GROUP, MAX_SIMDGROUPS, RowShape, size};
use super::{
    FC_KV_K_FORMAT, FC_KV_V_FORMAT, FC_USE_ALIBI, FC_USE_FP8_SCALES, FC_USE_PARTITIONING,
    FC_USE_SINKS, FC_USE_SOFTCAP, Kernels, MetalKernelError, PagedAttentionDType,
};

// the KV_* constants of kernels/metal/pagedattention.metal and kv_rows.metal
const CHUNK: usize = 16;
const MAX_HEADS: usize = 4;
// from this many on the GPU is full, and single heads run up to 14% faster on half the simdgroups each
const MANY_GROUPS: usize = 256;
pub const PARTITION: usize = 512;
pub const MAX_HEAD_SIZE: usize = 512;

/// How a cache stores a row: a quantized width of `kv_quant`, or one of the float types.
#[derive(Clone, Copy)]
pub struct RowFormat(pub u16);

impl RowFormat {
    pub const E4M3: Self = Self(100);
    pub const F16: Self = Self(101);
    pub const BF16: Self = Self(102);
    pub const F32: Self = Self(103);

    fn is_float(self) -> bool {
        self.0 >= Self::E4M3.0
    }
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

pub struct Attention<'a> {
    pub q: At<'a>,
    pub key_cache: At<'a>,
    pub value_cache: At<'a>,
    pub block_tables: At<'a>,
    pub context_lens: At<'a>,
    /// What an FP8 cache's K and V are multiplied by.
    pub scales: Option<[At<'a>; 2]>,
    pub alibi_slopes: Option<At<'a>>,
    pub sinks: Option<At<'a>>,
    /// Scratch for contexts over `PARTITION`: outputs, `[seqs, heads, partitions, head size]` f32, and each one's
    /// largest score and sum of weights.
    pub partials: Option<[&'a Buffer; 2]>,
    pub out: &'a Buffer,
    pub ty: PagedAttentionDType,
    pub k_format: RowFormat,
    pub v_format: RowFormat,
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

    let name = format!("paged_attention_{}_h{at_once}", call.ty.to_repr());
    let constants = shape.constants(vec![
        (FC_KV_K_FORMAT, Value::U16(call.k_format.0)),
        (FC_KV_V_FORMAT, Value::U16(call.v_format.0)),
        (FC_USE_PARTITIONING, Value::Bool(call.partials.is_some())),
        (FC_USE_FP8_SCALES, Value::Bool(call.scales.is_some())),
        (FC_USE_ALIBI, Value::Bool(call.alibi_slopes.is_some())),
        (FC_USE_SINKS, Value::Bool(call.sinks.is_some())),
        (FC_USE_SOFTCAP, Value::Bool(call.use_softcap)),
    ]);
    let pipeline = kernels.load_pipeline_with_constants(device, name, constants)?;
    encoder.set_compute_pipeline_state(&pipeline);
    if let Some([outputs, stats]) = call.partials {
        encoder.set_output_buffer(0, Some(outputs), 0);
        encoder.set_output_buffer(1, Some(stats), 0);
    } else {
        encoder.set_output_buffer(2, Some(call.out), 0);
    }
    encoder.set_input_buffer(3, Some(call.q.0), call.q.1);
    encoder.set_input_buffer(4, Some(call.key_cache.0), call.key_cache.1);
    encoder.set_input_buffer(5, Some(call.value_cache.0), call.value_cache.1);
    encoder.set_input_buffer(6, Some(call.block_tables.0), call.block_tables.1);
    encoder.set_input_buffer(7, Some(call.context_lens.0), call.context_lens.1);
    encoder.set_bytes(8, &call.args);
    if let Some([k, v]) = call.scales {
        encoder.set_input_buffer(9, Some(k.0), k.1);
        encoder.set_input_buffer(10, Some(v.0), v.1);
    }
    if let Some(slopes) = call.alibi_slopes {
        encoder.set_input_buffer(11, Some(slopes.0), slopes.1);
    }
    if let Some(sinks) = call.sinks {
        encoder.set_input_buffer(12, Some(sinks.0), sinks.1);
    }
    // a float3 takes a float4's room
    let head_bytes = at_once.next_power_of_two() * size_of::<f32>();
    // the query, then the output in up to MAX_SIMDGROUPS parts
    let values = head_size.max(MAX_SIMDGROUPS * GROUP);
    encoder.set_threadgroup_memory_length(0, values * head_bytes);
    let groups = size(
        kv_heads * group.div_ceil(at_once),
        call.num_seqs,
        call.args.partitions as usize,
    );
    let mut simdgroups = MAX_SIMDGROUPS;
    if !call.v_format.is_float() {
        // each simdgroup sums whole chunks of the values
        simdgroups = (head_size / CHUNK).min(MAX_SIMDGROUPS);
    } else if at_once == 1 && groups.width * groups.height * groups.depth >= MANY_GROUPS {
        simdgroups /= 2;
    }
    // a pipeline of many registers may take fewer threads
    let threads = (simdgroups * GROUP).min(pipeline.max_total_threads_per_threadgroup());
    encoder.dispatch_thread_groups(groups, size(threads, 1, 1));

    let Some([outputs, stats]) = call.partials else {
        return Ok(());
    };
    let name = format!("paged_attention_reduce_{}", call.ty.to_repr());
    let constants = shape.constants(vec![
        (FC_KV_V_FORMAT, Value::U16(call.v_format.0)),
        (FC_USE_SINKS, Value::Bool(call.sinks.is_some())),
    ]);
    let pipeline = kernels.load_pipeline_with_constants(device, name, constants)?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_input_buffer(0, Some(outputs), 0);
    encoder.set_input_buffer(1, Some(stats), 0);
    encoder.set_output_buffer(2, Some(call.out), 0);
    encoder.set_input_buffer(3, Some(call.context_lens.0), call.context_lens.1);
    encoder.set_bytes(4, &call.args);
    if let Some(sinks) = call.sinks {
        encoder.set_input_buffer(5, Some(sinks.0), sinks.1);
    }
    let threads = head_size
        .next_multiple_of(GROUP)
        .min(MAX_SIMDGROUPS * GROUP);
    encoder.dispatch_thread_groups(size(heads, call.num_seqs, 1), size(threads, 1, 1));
    Ok(())
}

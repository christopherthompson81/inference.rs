use candle_metal_kernels::metal::{ComputeCommandEncoder, Device, Value};

use super::utils::{At, RowShape, size};
use super::{FC_KV_BITS, Kernels, MetalKernelError, PagedAttentionDType};

#[repr(C)]
pub struct RowsArgs {
    pub kv_heads: i32,
    pub src_stride: i32,
    pub num_seqs: i32,
    pub table_stride: i32,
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

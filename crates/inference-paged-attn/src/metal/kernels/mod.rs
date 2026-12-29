use candle_metal_kernels::metal::{
    Buffer, ComputeCommandEncoder, ComputePipeline, ConstantValues, Device, Function, Library,
    Value,
};
use inference_tensor::{DType, MetalStorage};
use objc2_metal::{MTLDevice, MTLSize};
use std::sync::{Mutex, OnceLock, RwLock};
use std::{collections::HashMap, ffi::c_void};

pub mod quant;
pub mod utils;
use utils::{EncoderProvider, RawBytesEncoder};

// Backward-compatible aliases to ease migration from the `metal` crate API.
type ComputeCommandEncoderRef = ComputeCommandEncoder;
type ComputePipelineState = ComputePipeline;

#[cfg(target_os = "macos")]
const KERNELS: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/inference_paged_attention.metallib"
));
#[cfg(target_os = "ios")]
const KERNELS: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/inference_paged_attention_ios.metallib"
));
#[cfg(target_os = "tvos")]
const KERNELS: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/inference_paged_attention_tvos.metallib"
));

include!("source_set.rs");

// The indices in kernels/metal/function_constants.metal
const FC_USE_PARTITIONING: usize = 10;
const FC_USE_ALIBI: usize = 20;
const FC_USE_FP8_SCALES: usize = 30;
const FC_USE_SINKS: usize = 40;
const FC_KV_BITS: usize = 50;
const FC_KV_K_BITS: usize = 51;
const FC_KV_V_BITS: usize = 52;
const FC_KV_HEAD_SIZE: usize = 53;
const FC_KV_BLOCK_SIZE: usize = 54;
const FC_USE_SOFTCAP: usize = 55;

#[derive(thiserror::Error, Debug)]
pub enum MetalKernelError {
    #[error("Could not lock kernel map: {0}")]
    LockError(String),
    #[error("Error while loading function: {0:?}")]
    LoadFunctionError(String),
    #[error("Failed to create pipeline")]
    FailedToCreatePipeline(String),
    #[error("dtype mismatch, got {got:?}, expected {expected:?}")]
    DTypeMismatch { expected: Vec<DType>, got: DType },
    #[error("Failed to compile Metal shader: {0}")]
    CompilationError(String),
}

impl<T> From<std::sync::PoisonError<T>> for MetalKernelError {
    fn from(e: std::sync::PoisonError<T>) -> Self {
        Self::LockError(e.to_string())
    }
}

fn compile_kernels_at_runtime(device: &Device) -> Result<Library, MetalKernelError> {
    inference_metal_compile::compile_runtime_library(device, &PAGED_ATTENTION_METAL_SOURCE_SET)
        .map_err(MetalKernelError::CompilationError)
}

// A device's registry ID, a function's name and its constants
type PipelineKey = (u64, String, Option<ConstantValues>);

#[derive(Debug)]
pub struct Kernels {
    libraries: Mutex<HashMap<u64, Library>>,
    pipelines: RwLock<HashMap<PipelineKey, ComputePipelineState>>,
}

impl Kernels {
    /// The process's kernels, whose pipelines each load once.
    pub fn shared() -> &'static Self {
        static SHARED: OnceLock<Kernels> = OnceLock::new();
        SHARED.get_or_init(|| Self {
            libraries: Mutex::default(),
            pipelines: RwLock::default(),
        })
    }

    /// The device's library, precompiled or compiled now; the lock is held meanwhile so it is compiled once.
    fn load_library(&self, device: &Device) -> Result<Library, MetalKernelError> {
        let mut libraries = self.libraries.lock()?;
        if let Some(lib) = libraries.get(&device.registry_id()) {
            return Ok(lib.clone());
        }
        // Try to load precompiled metallib first (faster startup)
        let lib = if !KERNELS.is_empty() {
            // Load precompiled metallib directly from embedded bytes via DispatchData.
            // This avoids writing to a temp file, which can fail in sandboxed
            // environments (e.g. macOS apps distributed via TestFlight).
            // https://github.com/EricLBuehler/mistral.rs/issues/1897
            let data = dispatch2::DispatchData::from_static_bytes(KERNELS);

            let raw_lib = device
                .as_ref()
                .newLibraryWithData_error(&data)
                .map_err(|e| {
                    MetalKernelError::CompilationError(format!(
                        "Failed to load precompiled metallib: {e}"
                    ))
                })?;
            Library::new(raw_lib)
        } else {
            // Fall back to runtime compilation if precompiled lib is not available
            // (e.g., when INFERENCE_RS_METAL_PRECOMPILE=0)
            compile_kernels_at_runtime(device)?
        };
        libraries.insert(device.registry_id(), lib.clone());
        Ok(lib)
    }

    fn load_function(
        &self,
        device: &Device,
        name: &str,
        constants: Option<&ConstantValues>,
    ) -> Result<Function, MetalKernelError> {
        let func = self
            .load_library(device)?
            .get_function(name, constants)
            .map_err(|e| MetalKernelError::LoadFunctionError(e.to_string()))?;
        Ok(func)
    }

    /// Load the give pipeline
    /// loads the library from source, then gets the function [`name`] from
    /// that source
    fn load_pipeline_with_constants(
        &self,
        device: &Device,
        name: String,
        constants: Option<ConstantValues>,
    ) -> Result<ComputePipelineState, MetalKernelError> {
        let key = (device.registry_id(), name, constants);
        if let Some(pipeline) = self.pipelines.read()?.get(&key) {
            return Ok(pipeline.clone());
        }
        // Built outside the lock so other threads keep dispatching; the first of two equal builds stays.
        let func = self.load_function(device, &key.1, key.2.as_ref())?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| MetalKernelError::FailedToCreatePipeline(e.to_string()))?;
        Ok(self
            .pipelines
            .write()?
            .entry(key)
            .or_insert(pipeline)
            .clone())
    }

    /// Load the give pipeline
    /// loads the library from source, then gets the function [`name`] from
    /// that source (without constants)
    pub fn load_pipeline(
        &self,
        device: &Device,
        name: String,
    ) -> Result<ComputePipelineState, MetalKernelError> {
        self.load_pipeline_with_constants(device, name, None)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn call_copy_blocks(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    ty: DType,
    key_cache: &Buffer,
    key_cache_offset: usize,
    value_cache: &Buffer,
    value_cache_offset: usize,
    block_mapping: &Buffer,
    block_mapping_offset: usize,
    num_pairs: usize,
    numel_per_block_key: i32,
    numel_per_block_value: i32,
) -> Result<(), MetalKernelError> {
    let name = match ty {
        DType::F32 => "copy_blocks_float",
        DType::BF16 => "copy_blocks_bfloat16_t",
        DType::F16 => "copy_blocks_half",
        DType::F8E4M3 | DType::U8 => "copy_blocks_uchar",
        DType::I16 => "copy_blocks_ushort",
        other => {
            return Err(MetalKernelError::DTypeMismatch {
                expected: vec![
                    DType::F32,
                    DType::F16,
                    DType::BF16,
                    DType::F8E4M3,
                    DType::U8,
                    DType::I16,
                ],
                got: other,
            });
        }
    };
    let pipeline = kernels.load_pipeline(device, name.to_string())?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    // key_cache and value_cache are read+written by copy_blocks; mark as outputs.
    encoder.set_output_buffer(0, Some(key_cache), key_cache_offset);
    encoder.set_output_buffer(1, Some(value_cache), value_cache_offset);
    encoder.set_input_buffer(2, Some(block_mapping), block_mapping_offset);
    encoder.set_bytes(3, &numel_per_block_key);
    encoder.set_bytes(4, &numel_per_block_value);

    let thread_groups_count = MTLSize {
        width: num_pairs,
        height: 1,
        depth: 1,
    };
    let thread_group_size = MTLSize {
        width: (numel_per_block_key.max(numel_per_block_value) as usize)
            .min(pipeline.max_total_threads_per_threadgroup()),
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups_count, thread_group_size);
    Ok(())
}

#[derive(Debug)]
pub enum PagedAttentionDType {
    F16 = 0,
    BF16 = 1,
    F32 = 2,
    F8E4M3 = 3,
}

impl PagedAttentionDType {
    fn to_repr(&self) -> &'static str {
        match self {
            PagedAttentionDType::F32 => "float",
            PagedAttentionDType::BF16 => "bfloat16_t",
            PagedAttentionDType::F16 => "half",
            PagedAttentionDType::F8E4M3 => "uchar",
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn call_reshape_and_cache(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    kv_ty: PagedAttentionDType,
    cache_ty: PagedAttentionDType,
    key: &Buffer,
    key_offset: usize,
    value: &Buffer,
    value_offset: usize,
    key_cache: &Buffer,
    key_cache_offset: usize,
    value_cache: &Buffer,
    value_cache_offset: usize,
    slot_mapping: &Buffer,
    slot_mapping_offset: usize,
    k_v_scale: Option<(Buffer, Buffer)>,
    num_tokens: i32,
    num_heads: i32,
    head_size: i32,
    block_size: i32,
    x: i32,
    key_stride: i32,
    value_stride: i32,
) -> Result<(), MetalKernelError> {
    let name = format!(
        "reshape_and_cache_kv_{}_cache_{}",
        kv_ty.to_repr(),
        cache_ty.to_repr()
    );

    let constants = Some(ConstantValues::new(vec![(
        FC_USE_FP8_SCALES,
        Value::Bool(k_v_scale.is_some()),
    )]));

    let pipeline = kernels.load_pipeline_with_constants(device, name, constants)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_input_buffer(0, Some(key), key_offset);
    encoder.set_input_buffer(1, Some(value), value_offset);
    encoder.set_output_buffer(2, Some(key_cache), key_cache_offset);
    encoder.set_output_buffer(3, Some(value_cache), value_cache_offset);
    encoder.set_input_buffer(4, Some(slot_mapping), slot_mapping_offset);
    if let Some((k_scale, v_scale)) = k_v_scale {
        encoder.set_input_buffer(5, Some(&k_scale), 0_usize);
        encoder.set_input_buffer(6, Some(&v_scale), 0_usize);
    }
    encoder.set_bytes_raw(
        7,
        core::mem::size_of_val(&key_stride),
        &key_stride as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        8,
        core::mem::size_of_val(&value_stride),
        &value_stride as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        9,
        core::mem::size_of_val(&num_heads),
        &num_heads as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        10,
        core::mem::size_of_val(&head_size),
        &head_size as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        11,
        core::mem::size_of_val(&block_size),
        &block_size as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        12,
        core::mem::size_of_val(&x),
        &x as *const _ as *const c_void,
    );

    let thread_groups_count = MTLSize {
        width: num_tokens as usize,
        height: 1,
        depth: 1,
    };
    let threads_per_threadgroup = MTLSize {
        width: (num_heads * head_size).min(512) as usize,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups_count, threads_per_threadgroup);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_paged_attention_v1(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    ty: PagedAttentionDType,
    cache_ty: PagedAttentionDType,
    q: &Buffer,
    q_offset: usize,
    k_cache: &Buffer,
    k_cache_offset: usize,
    v_cache: &Buffer,
    v_cache_offset: usize,
    block_tables: &Buffer,
    block_tables_offset: usize,
    context_lens: &Buffer,
    context_lens_offset: usize,
    k_v_scale: Option<(Buffer, Buffer)>,
    alibi_storage_and_offset: Option<(MetalStorage, usize)>,
    output: &Buffer,
    num_kv_heads: i32,
    scale: f32,
    softcapping: f32,
    block_size: i32,
    max_context_len: i32,
    num_seqs: i32,
    num_heads: i32,
    head_size: i32,
    max_num_blocks_per_seq: i32,
    q_stride: i32,
    kv_block_stride: i32,
    kv_head_stride: i32,
    sinks: Option<(&Buffer, usize)>,
) -> Result<(), MetalKernelError> {
    const NUM_THREADS: usize = 256;
    const NUM_SIMD_LANES: usize = 32;

    // v1 has no partition
    let name = format!(
        "paged_attention_{}_cache_{}_hs{head_size}_bs{block_size}_nt{NUM_THREADS}_nsl{NUM_SIMD_LANES}_ps0",
        ty.to_repr(),
        cache_ty.to_repr()
    );

    let constants = Some(ConstantValues::new(vec![
        (FC_USE_PARTITIONING, Value::Bool(false)),
        (
            FC_USE_ALIBI,
            Value::Bool(alibi_storage_and_offset.is_some()),
        ),
        (FC_USE_FP8_SCALES, Value::Bool(k_v_scale.is_some())),
        (FC_USE_SINKS, Value::Bool(sinks.is_some())),
    ]));

    let pipeline = kernels.load_pipeline_with_constants(device, name, constants)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    let num_simds = NUM_THREADS / NUM_SIMD_LANES;
    let padded_max_context_len = ((max_context_len + block_size - 1) / block_size) * block_size;
    let logits_size = padded_max_context_len * std::mem::size_of::<f32>() as i32;
    let outputs_size = (num_simds as i32 / 2) * head_size * std::mem::size_of::<f32>() as i32;
    let shared_mem_size = logits_size.max(outputs_size);
    encoder.set_threadgroup_memory_length(0, shared_mem_size as usize);

    encoder.set_output_buffer(2, Some(output), 0_usize);
    encoder.set_input_buffer(3, Some(q), q_offset);
    encoder.set_input_buffer(4, Some(k_cache), k_cache_offset);
    encoder.set_input_buffer(5, Some(v_cache), v_cache_offset);
    if let Some((k_scale, v_scale)) = &k_v_scale {
        encoder.set_input_buffer(6, Some(k_scale), 0_usize);
        encoder.set_input_buffer(7, Some(v_scale), 0_usize);
    }
    encoder.set_bytes_raw(
        8,
        core::mem::size_of_val(&num_kv_heads),
        &num_kv_heads as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        9,
        core::mem::size_of_val(&scale),
        &scale as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        10,
        core::mem::size_of_val(&softcapping),
        &softcapping as *const _ as *const c_void,
    );
    encoder.set_input_buffer(11, Some(block_tables), block_tables_offset);
    encoder.set_input_buffer(12, Some(context_lens), context_lens_offset);
    encoder.set_bytes_raw(
        13,
        core::mem::size_of_val(&max_num_blocks_per_seq),
        &max_num_blocks_per_seq as *const _ as *const c_void,
    );
    if let Some((alibi, alibi_offset)) = alibi_storage_and_offset {
        encoder.set_input_buffer(14, Some(alibi.buffer()), alibi_offset);
    }
    encoder.set_bytes_raw(
        15,
        core::mem::size_of_val(&q_stride),
        &q_stride as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        16,
        core::mem::size_of_val(&kv_block_stride),
        &kv_block_stride as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        17,
        core::mem::size_of_val(&kv_head_stride),
        &kv_head_stride as *const _ as *const c_void,
    );
    if let Some((sinks_buf, sinks_offset)) = sinks {
        encoder.set_input_buffer(18, Some(sinks_buf), sinks_offset);
    }

    let thread_groups_count = MTLSize {
        width: num_heads as usize,
        height: num_seqs as usize,
        depth: 1,
    };
    let thread_group_size = MTLSize {
        width: NUM_THREADS,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups_count, thread_group_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_paged_attention_v2(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    ty: PagedAttentionDType,
    cache_ty: PagedAttentionDType,
    exp_sums: &Buffer,
    max_logits: &Buffer,
    q: &Buffer,
    q_offset: usize,
    k_cache: &Buffer,
    k_cache_offset: usize,
    v_cache: &Buffer,
    v_cache_offset: usize,
    block_tables: &Buffer,
    block_tables_offset: usize,
    context_lens: &Buffer,
    context_lens_offset: usize,
    k_v_scale: Option<(Buffer, Buffer)>,
    alibi_storage_and_offset: Option<(MetalStorage, usize)>,
    tmp_out: &Buffer,
    output: &Buffer,
    num_kv_heads: i32,
    scale: f32,
    softcapping: f32,
    block_size: i32,
    max_context_len: i32,
    num_seqs: i32,
    num_heads: i32,
    head_size: i32,
    max_num_blocks_per_seq: i32,
    q_stride: i32,
    kv_block_stride: i32,
    kv_head_stride: i32,
    sinks: Option<(&Buffer, usize)>,
) -> Result<(), MetalKernelError> {
    const NUM_THREADS: usize = 256;
    const PARTITION_SIZE: usize = 512;
    const NUM_SIMD_LANES: usize = 32;

    // Initial paged attention kernel
    {
        // v2 has partition.
        let name = format!(
            "paged_attention_{}_cache_{}_hs{head_size}_bs{block_size}_nt{NUM_THREADS}_nsl{NUM_SIMD_LANES}_ps{PARTITION_SIZE}",
            ty.to_repr(),
            cache_ty.to_repr()
        );

        // v2 has partition.
        // Handle alibi
        let constants = Some(ConstantValues::new(vec![
            (FC_USE_PARTITIONING, Value::Bool(true)),
            (
                FC_USE_ALIBI,
                Value::Bool(alibi_storage_and_offset.is_some()),
            ),
            (FC_USE_FP8_SCALES, Value::Bool(k_v_scale.is_some())),
            (FC_USE_SINKS, Value::Bool(sinks.is_some())),
        ]));

        let pipeline = kernels.load_pipeline_with_constants(device, name, constants)?;

        let encoder = ep.encoder();
        let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);

        let num_simds = NUM_THREADS / NUM_SIMD_LANES;
        let max_num_partitions =
            (max_context_len + PARTITION_SIZE as i32 - 1) / PARTITION_SIZE as i32;
        let logits_size = PARTITION_SIZE as i32 * std::mem::size_of::<f32>() as i32;
        let outputs_size = (num_simds as i32 / 2) * head_size * std::mem::size_of::<f32>() as i32;
        let shared_mem_size = logits_size.max(outputs_size);
        encoder.set_threadgroup_memory_length(0, shared_mem_size as usize);

        encoder.set_output_buffer(0, Some(exp_sums), 0_usize);
        encoder.set_output_buffer(1, Some(max_logits), 0_usize);
        encoder.set_output_buffer(2, Some(tmp_out), 0_usize);
        encoder.set_input_buffer(3, Some(q), q_offset);
        encoder.set_input_buffer(4, Some(k_cache), k_cache_offset);
        encoder.set_input_buffer(5, Some(v_cache), v_cache_offset);
        if let Some((k_scale, v_scale)) = &k_v_scale {
            encoder.set_input_buffer(6, Some(k_scale), 0_usize);
            encoder.set_input_buffer(7, Some(v_scale), 0_usize);
        }
        encoder.set_bytes_raw(
            8,
            core::mem::size_of_val(&num_kv_heads),
            &num_kv_heads as *const _ as *const c_void,
        );
        encoder.set_bytes_raw(
            9,
            core::mem::size_of_val(&scale),
            &scale as *const _ as *const c_void,
        );
        encoder.set_bytes_raw(
            10,
            core::mem::size_of_val(&softcapping),
            &softcapping as *const _ as *const c_void,
        );
        encoder.set_input_buffer(11, Some(block_tables), block_tables_offset);
        encoder.set_input_buffer(12, Some(context_lens), context_lens_offset);
        encoder.set_bytes_raw(
            13,
            core::mem::size_of_val(&max_num_blocks_per_seq),
            &max_num_blocks_per_seq as *const _ as *const c_void,
        );
        if let Some((alibi, alibi_offset)) = alibi_storage_and_offset {
            encoder.set_input_buffer(14, Some(alibi.buffer()), alibi_offset);
        }
        encoder.set_bytes_raw(
            15,
            core::mem::size_of_val(&q_stride),
            &q_stride as *const _ as *const c_void,
        );
        encoder.set_bytes_raw(
            16,
            core::mem::size_of_val(&kv_block_stride),
            &kv_block_stride as *const _ as *const c_void,
        );
        encoder.set_bytes_raw(
            17,
            core::mem::size_of_val(&kv_head_stride),
            &kv_head_stride as *const _ as *const c_void,
        );
        if let Some((sinks_buf, sinks_offset)) = sinks {
            encoder.set_input_buffer(18, Some(sinks_buf), sinks_offset);
        }

        let thread_groups_count = MTLSize {
            width: num_heads as usize,
            height: num_seqs as usize,
            depth: max_num_partitions as usize,
        };
        let thread_group_size = MTLSize {
            width: NUM_THREADS,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(thread_groups_count, thread_group_size);
    }

    // Paged attention reduce kernel
    {
        let name = match ty {
            PagedAttentionDType::F32 => "paged_attention_v2_reduce_float",
            PagedAttentionDType::BF16 => "paged_attention_v2_reduce_bfloat16_t",
            PagedAttentionDType::F16 => "paged_attention_v2_reduce_half",
            PagedAttentionDType::F8E4M3 => {
                return Err(MetalKernelError::DTypeMismatch {
                    expected: vec![DType::F32, DType::F16, DType::BF16],
                    got: DType::F8E4M3,
                });
            }
        };
        let mut name = name.to_string();
        name.push_str(&format!("_hs{head_size}"));
        name.push_str(&format!("_nt{NUM_THREADS}"));
        name.push_str(&format!("_nsl{NUM_SIMD_LANES}"));
        name.push_str(&format!("_ps{PARTITION_SIZE}"));

        let reduce_constants = Some(ConstantValues::new(vec![(
            FC_USE_SINKS,
            Value::Bool(sinks.is_some()),
        )]));
        let pipeline = kernels.load_pipeline_with_constants(device, name, reduce_constants)?;

        let encoder = ep.encoder();
        let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);

        let max_num_partitions =
            (max_context_len + PARTITION_SIZE as i32 - 1) / PARTITION_SIZE as i32;
        let reduce_shared_mem_size = 2 * max_num_partitions * std::mem::size_of::<f32>() as i32;
        encoder.set_threadgroup_memory_length(0, reduce_shared_mem_size as usize);

        encoder.set_output_buffer(0, Some(output), 0_usize);
        encoder.set_input_buffer(1, Some(exp_sums), 0_usize);
        encoder.set_input_buffer(2, Some(max_logits), 0_usize);
        encoder.set_input_buffer(3, Some(tmp_out), 0_usize);
        encoder.set_input_buffer(4, Some(context_lens), context_lens_offset);
        encoder.set_bytes_raw(
            5,
            core::mem::size_of_val(&max_num_partitions),
            &max_num_partitions as *const _ as *const c_void,
        );
        if let Some((sinks_buf, sinks_offset)) = sinks {
            encoder.set_input_buffer(6, Some(sinks_buf), sinks_offset);
        }

        let thread_groups_count = MTLSize {
            width: num_heads as usize,
            height: num_seqs as usize,
            depth: 1,
        };
        let thread_group_size = MTLSize {
            width: NUM_THREADS,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(thread_groups_count, thread_group_size);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_gather_kv_cache(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    cache_ty: PagedAttentionDType,
    out_ty: PagedAttentionDType,
    key_cache: &Buffer,
    key_cache_offset: usize,
    value_cache: &Buffer,
    value_cache_offset: usize,
    k_out: &Buffer,
    k_out_offset: usize,
    v_out: &Buffer,
    v_out_offset: usize,
    k_v_scale: Option<(&Buffer, &Buffer)>,
    block_table: &Buffer,
    block_table_offset: usize,
    cu_seq_lens: &Buffer,
    cu_seq_lens_offset: usize,
    num_tokens: i32,
    num_seqs: i32,
    block_size: i32,
    block_table_stride: i32,
    num_kv_heads: i32,
    head_size: i32,
    x: i32,
) -> Result<(), MetalKernelError> {
    let name = format!(
        "gather_kv_cache_cache_{}_out_{}",
        cache_ty.to_repr(),
        out_ty.to_repr()
    );

    let constants = Some(ConstantValues::new(vec![(
        FC_USE_FP8_SCALES,
        Value::Bool(k_v_scale.is_some()),
    )]));

    let pipeline = kernels.load_pipeline_with_constants(device, name, constants)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_input_buffer(0, Some(key_cache), key_cache_offset);
    encoder.set_input_buffer(1, Some(value_cache), value_cache_offset);
    encoder.set_output_buffer(2, Some(k_out), k_out_offset);
    encoder.set_output_buffer(3, Some(v_out), v_out_offset);
    if let Some((k_scale, v_scale)) = k_v_scale {
        encoder.set_input_buffer(4, Some(k_scale), 0_usize);
        encoder.set_input_buffer(5, Some(v_scale), 0_usize);
    }
    encoder.set_input_buffer(6, Some(block_table), block_table_offset);
    encoder.set_input_buffer(7, Some(cu_seq_lens), cu_seq_lens_offset);
    encoder.set_bytes_raw(
        8,
        core::mem::size_of_val(&num_tokens),
        &num_tokens as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        9,
        core::mem::size_of_val(&num_seqs),
        &num_seqs as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        10,
        core::mem::size_of_val(&block_size),
        &block_size as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        11,
        core::mem::size_of_val(&block_table_stride),
        &block_table_stride as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        12,
        core::mem::size_of_val(&num_kv_heads),
        &num_kv_heads as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        13,
        core::mem::size_of_val(&head_size),
        &head_size as *const _ as *const c_void,
    );
    encoder.set_bytes_raw(
        14,
        core::mem::size_of_val(&x),
        &x as *const _ as *const c_void,
    );

    let thread_groups_count = MTLSize {
        width: num_tokens as usize,
        height: 1,
        depth: 1,
    };
    let threads_per_threadgroup = MTLSize {
        width: (num_kv_heads * head_size).min(512) as usize,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups_count, threads_per_threadgroup);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_kv_scale_update(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    ty: PagedAttentionDType,
    k: &Buffer,
    k_offset: usize,
    v: &Buffer,
    v_offset: usize,
    k_scale: &Buffer,
    v_scale: &Buffer,
    num_elements: i64,
) -> Result<(), MetalKernelError> {
    let name = match ty {
        PagedAttentionDType::F32 => "kv_scale_update_float",
        PagedAttentionDType::BF16 => "kv_scale_update_bfloat16_t",
        PagedAttentionDType::F16 => "kv_scale_update_half",
        PagedAttentionDType::F8E4M3 => {
            return Err(MetalKernelError::DTypeMismatch {
                expected: vec![DType::F32, DType::F16, DType::BF16],
                got: DType::F8E4M3,
            });
        }
    };

    let pipeline = kernels.load_pipeline(device, name.to_string())?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_input_buffer(0, Some(k), k_offset);
    encoder.set_input_buffer(1, Some(v), v_offset);
    encoder.set_output_buffer(2, Some(k_scale), 0);
    encoder.set_output_buffer(3, Some(v_scale), 0);
    encoder.set_bytes_raw(
        4,
        core::mem::size_of_val(&num_elements),
        &num_elements as *const _ as *const c_void,
    );

    const THREADS_PER_GROUP: usize = 512;
    let num_groups = (num_elements as usize)
        .div_ceil(THREADS_PER_GROUP)
        .min(65535);

    // Shared memory for reduction: THREADS_PER_GROUP floats each for k and v maxima
    encoder.set_threadgroup_memory_length(0, THREADS_PER_GROUP * std::mem::size_of::<f32>());
    encoder.set_threadgroup_memory_length(1, THREADS_PER_GROUP * std::mem::size_of::<f32>());

    let thread_groups_count = MTLSize {
        width: num_groups,
        height: 1,
        depth: 1,
    };
    let thread_group_size = MTLSize {
        width: THREADS_PER_GROUP,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups_count, thread_group_size);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ConstantValues, FC_USE_FP8_SCALES, Kernels, Value, compile_kernels_at_runtime};
    use inference_tensor::{Device, Result};

    // Precompiled builds compile each file alone, so only this sees one file's names or constants clash with another's
    #[test]
    fn metal_runtime_source_compiles() -> Result<()> {
        let device = Device::new_metal(0)?;
        compile_kernels_at_runtime(device.as_metal_device()?.device())
            .map_err(inference_tensor::Error::wrap)?;
        Ok(())
    }

    // Each thread has its own handle to the GPU, as engines do
    #[test]
    fn metal_threads_share_a_pipeline_and_constants_do_not() {
        const THREADS: usize = 8;
        let load = |fp8_scales: bool| {
            let device = Device::new_metal(0).unwrap();
            let constants = ConstantValues::new(vec![(FC_USE_FP8_SCALES, Value::Bool(fp8_scales))]);
            let pipeline = Kernels::shared()
                .load_pipeline_with_constants(
                    device.as_metal_device().unwrap().device(),
                    "reshape_and_cache_kv_half_cache_uchar".to_string(),
                    Some(constants),
                )
                .unwrap();
            std::ptr::from_ref(pipeline.as_ref()).addr()
        };
        let [scaled, unscaled] = [true, false].map(|fp8_scales| {
            let loaded: Vec<usize> = std::thread::scope(|scope| {
                let threads: Vec<_> = (0..THREADS)
                    .map(|_| scope.spawn(move || load(fp8_scales)))
                    .collect();
                threads.into_iter().map(|t| t.join().unwrap()).collect()
            });
            assert!(loaded.iter().all(|&pipeline| pipeline == loaded[0]));
            loaded[0]
        });
        assert_ne!(scaled, unscaled);
    }
}

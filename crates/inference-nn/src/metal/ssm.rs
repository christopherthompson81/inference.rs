//! Metal selective scan kernel for Mamba SSM: a prompt chunk's scan in one dispatch.

#![allow(clippy::cast_possible_truncation)]

#[cfg(feature = "metal")]
use inference_tensor::backend::BackendStorage;
#[cfg(feature = "metal")]
use inference_tensor::{DType, Result, Storage, Tensor};

#[cfg(feature = "metal")]
use candle_metal_kernels::metal::{
    Buffer, ComputeCommandEncoder, ComputePipeline, Device as MetalRawDevice, Library,
};

#[cfg(feature = "metal")]
use objc2_metal::{MTLCompileOptions, MTLMathMode, MTLSize};

#[cfg(feature = "metal")]
use std::collections::HashMap;

#[cfg(feature = "metal")]
use std::sync::{OnceLock, RwLock};

#[cfg(feature = "metal")]
static SSM_LIBRARY: OnceLock<Library> = OnceLock::new();

#[cfg(feature = "metal")]
type Pipelines = HashMap<String, ComputePipeline>;

#[cfg(feature = "metal")]
static SSM_PIPELINES: OnceLock<RwLock<Pipelines>> = OnceLock::new();

// SIMD_SIZE in ssm.metal
#[cfg(feature = "metal")]
const SCAN_LANES: usize = 32;
/// The largest state [`selective_scan_metal`] takes: 8 items a lane, the most ssm.metal instantiates.
pub const SCAN_MAX_STATE: usize = 256;

#[cfg(feature = "metal")]
const SSM_METAL_SOURCE: &str = include_str!("../../kernels/metal/ssm.metal");

#[cfg(feature = "metal")]
fn load_ssm_library(device: &MetalRawDevice) -> Result<Library> {
    if let Some(lib) = SSM_LIBRARY.get() {
        return Ok(lib.clone());
    }
    let compile_options = {
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Fast);
        opts
    };
    let lib = device
        .new_library_with_source(SSM_METAL_SOURCE, Some(&compile_options))
        .map_err(|e| {
            inference_tensor::Error::Msg(format!("Failed to compile SSM Metal kernels: {e}"))
        })?;
    Ok(SSM_LIBRARY.get_or_init(|| lib).clone())
}

#[cfg(feature = "metal")]
fn load_pipeline(device: &MetalRawDevice, name: &str) -> Result<ComputePipeline> {
    let pipelines_lock = SSM_PIPELINES.get_or_init(|| RwLock::new(Pipelines::new()));

    {
        let pipelines = pipelines_lock.read().map_err(|e| {
            inference_tensor::Error::Msg(format!("Failed to lock SSM pipeline cache: {e}"))
        })?;
        if let Some(pipeline) = pipelines.get(name) {
            return Ok(pipeline.clone());
        }
    }

    let lib = load_ssm_library(device)?;
    let func = lib.get_function(name, None).map_err(|e| {
        inference_tensor::Error::Msg(format!("Failed to load SSM Metal function '{name}': {e}"))
    })?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| {
            inference_tensor::Error::Msg(format!("Failed to create SSM pipeline for '{name}': {e}"))
        })?;

    let mut pipelines = pipelines_lock.write().map_err(|e| {
        inference_tensor::Error::Msg(format!("Failed to lock SSM pipeline cache for write: {e}"))
    })?;
    pipelines.insert(name.to_string(), pipeline.clone());
    Ok(pipeline)
}

#[cfg(feature = "metal")]
fn metal_buffer_and_offset(tensor: &Tensor) -> Result<(Buffer, usize)> {
    let (storage, layout) = tensor.storage_and_layout();
    match &*storage {
        Storage::Metal(m) => {
            let offset = layout.start_offset() * m.dtype().size_in_bytes();
            Ok((m.buffer().clone(), offset))
        }
        _ => inference_tensor::bail!("Expected Metal tensor"),
    }
}

// as `ScanDims` in ssm.metal lays it out
#[cfg(feature = "metal")]
#[repr(C)]
struct ScanDims {
    n_heads: i32,
    n_groups: i32,
    head_dim: i32,
    d_state: i32,
    seq_len: i32,
    a_per_state: i32,
    dt_min: f32,
    dt_max: f32,
}

/// The selective scan on Metal, over the inputs [`crate::ops::SelectiveScan`] describes (f32, B and C by group).
/// `state` `(batch, heads, head_dim, d_state)`, f32 and contiguous, is advanced in place. Returns `y`
/// `(batch, seq_len, heads, head_dim)`, f32.
#[cfg(feature = "metal")]
pub fn selective_scan_metal(scan: crate::ops::SelectiveScan<'_>, state: &Tensor) -> Result<Tensor> {
    let y = Tensor::zeros(scan.x.shape(), DType::F32, scan.x.device())?;
    scan_into(scan, state, &y)?;
    Ok(y)
}

#[cfg(feature = "metal")]
fn scan_into(scan: crate::ops::SelectiveScan<'_>, state: &Tensor, y: &Tensor) -> Result<()> {
    let (batch_size, seq_len, n_heads, head_dim) = scan.x.dims4()?;
    let (_, _, n_groups, d_state) = scan.b.dims4()?;
    if !n_heads.is_multiple_of(n_groups) {
        inference_tensor::bail!(
            "selective_scan_metal: {n_heads} heads do not split over {n_groups} groups"
        );
    }
    if d_state > SCAN_MAX_STATE {
        inference_tensor::bail!("selective_scan_metal: {d_state} states, over {SCAN_MAX_STATE}");
    }
    let a_per_state = d_state > 1 && scan.a.elem_count() == n_heads * d_state;
    let dims = ScanDims {
        n_heads: n_heads as i32,
        n_groups: n_groups as i32,
        head_dim: head_dim as i32,
        d_state: d_state as i32,
        seq_len: seq_len as i32,
        a_per_state: i32::from(a_per_state),
        dt_min: scan.dt_min,
        // fast math takes no infinities
        dt_max: scan.dt_max.min(f32::MAX),
    };

    let dev = scan.x.device().as_metal_device()?;
    let lane_items = d_state.div_ceil(SCAN_LANES).next_power_of_two();
    let kernel = if d_state == SCAN_LANES * lane_items && !a_per_state {
        "ssm_scan"
    } else {
        "ssm_scan_any"
    };
    let pipeline = load_pipeline(dev.device(), &format!("{kernel}_{lane_items}"))?;
    // the copies of strided inputs encode before this encoder opens
    let inputs = [
        scan.x,
        scan.dt,
        scan.a,
        scan.b,
        scan.c,
        scan.d,
        scan.dt_bias,
    ]
    .into_iter()
    .map(Tensor::contiguous)
    .collect::<Result<Vec<_>>>()?;

    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    for (i, input) in inputs.iter().enumerate() {
        let (buffer, offset) = metal_buffer_and_offset(input)?;
        encoder.set_input_buffer(i, Some(&buffer), offset);
    }
    for (i, output) in [state, y].into_iter().enumerate() {
        let (buffer, offset) = metal_buffer_and_offset(output)?;
        encoder.set_output_buffer(inputs.len() + i, Some(&buffer), offset);
    }
    encoder.set_bytes(inputs.len() + 2, &dims);
    encoder.dispatch_thread_groups(
        MTLSize {
            width: n_heads * head_dim,
            height: batch_size,
            depth: 1,
        },
        MTLSize {
            width: SCAN_LANES,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

#[cfg(not(feature = "metal"))]
pub fn selective_scan_metal(
    _scan: crate::ops::SelectiveScan<'_>,
    _state: &inference_tensor::Tensor,
) -> inference_tensor::Result<inference_tensor::Tensor> {
    inference_tensor::bail!("selective_scan_metal requires the metal feature")
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::*;
    use crate::ops::{SelectiveScan, selective_scan_cpu};
    use inference_tensor::Device;

    const BATCH: usize = 2;
    const SEQ: usize = 7;
    const TOLERANCE: f32 = 1e-4;

    fn rand(shape: &[usize]) -> Result<Tensor> {
        Tensor::randn(0f32, 0.5, shape, &Device::Cpu)
    }

    fn view(t: &[Tensor], dt_range: [f32; 2]) -> SelectiveScan<'_> {
        SelectiveScan {
            x: &t[0],
            dt: &t[1],
            a: &t[2],
            b: &t[3],
            c: &t[4],
            d: &t[5],
            dt_bias: &t[6],
            dt_min: dt_range[0],
            dt_max: dt_range[1],
        }
    }

    fn assert_close(label: &str, got: &Tensor, want: &Tensor) -> Result<()> {
        let error = (got.to_device(&Device::Cpu)? - want)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let scale = want.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            error < TOLERANCE * scale,
            "{label}: max error {error} at scale {scale}"
        );
        Ok(())
    }

    // the scan runs on the middle rows of a wider state and output, whose other rows must stay as they were
    fn check(
        [heads, groups, head_dim, d_state]: [usize; 4],
        a_per_state: bool,
        dt_range: [f32; 2],
    ) -> Result<()> {
        let label = format!("{heads} heads, {groups} groups, {d_state} states");
        let metal = Device::new_metal(0)?;
        let a = if a_per_state {
            rand(&[heads, d_state])?
        } else {
            rand(&[heads])?
        };
        let host = [
            rand(&[BATCH, SEQ, heads, head_dim])?,
            rand(&[BATCH, SEQ, heads])?,
            a.abs()?.neg()?,
            rand(&[BATCH, SEQ, groups, d_state])?,
            rand(&[BATCH, SEQ, groups, d_state])?,
            rand(&[heads])?,
            rand(&[heads])?,
        ];
        let on_metal = host
            .iter()
            .map(|t| t.to_device(&metal))
            .collect::<Result<Vec<_>>>()?;
        let states = rand(&[BATCH + 2, heads, head_dim, d_state])?;
        let outputs = rand(&[BATCH + 2, SEQ, heads, head_dim])?;
        let (metal_states, metal_outputs) = (states.to_device(&metal)?, outputs.to_device(&metal)?);
        scan_into(
            view(&on_metal, dt_range),
            &metal_states.narrow(0, 1, BATCH)?,
            &metal_outputs.narrow(0, 1, BATCH)?,
        )?;

        let mut state = states.narrow(0, 1, BATCH)?.copy()?;
        let y = selective_scan_cpu(view(&host, dt_range), &mut state)?;
        for (what, got, before, want) in [
            ("state", &metal_states, &states, &state),
            ("output", &metal_outputs, &outputs, &y),
        ] {
            assert_close(&format!("{label}: {what}"), &got.narrow(0, 1, BATCH)?, want)?;
            for row in [0, BATCH + 1] {
                assert_eq!(
                    got.get(row)?.flatten_all()?.to_vec1::<f32>()?,
                    before.get(row)?.flatten_all()?.to_vec1::<f32>()?,
                    "{label}: {what} row {row} is outside the scan"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn metal_scan_matches_the_cpu_scan_at_any_state_size() -> Result<()> {
        for d_state in [1, 5, 16, 31, 32, 40, 64, 96, 128, 200, 256] {
            check([6, 2, 8, d_state], false, [0.0, f32::INFINITY])?;
        }
        check([4, 1, 8, 48], false, [0.01, 0.8])
    }

    // Mamba 1: a channel a head, one group, A per state item
    #[test]
    fn metal_scan_with_a_per_state_item_matches_the_cpu_scan() -> Result<()> {
        for d_state in [8, 16, 40, 64] {
            check([24, 1, 1, d_state], true, [0.0, f32::INFINITY])?;
        }
        Ok(())
    }
}

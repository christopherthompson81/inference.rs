//! The op matrix's speed column: cases at real widths timed on a GPU backend (CUDA events, the Vulkan kit's per-kernel
//! GPU times), each against the least time its work can take at the device's measured peaks, so a path that runs but
//! slowly shows as a small share of its bound. Timings drift run to run, so the table is reported, never asserted.

use std::sync::Arc;

use crate::{DType, Device, Result, Tensor};

/// Set (with a path) to write the table there as markdown as well as printing it.
pub const TABLE_ENV: &str = "INFERENCE_OP_MATRIX_SPEED_TABLE";
/// Set (with a substring) to time only cases whose name contains it.
pub const FILTER_ENV: &str = "INFERENCE_OP_MATRIX_SPEED_FILTER";

// calls before timing (pipelines built, pools filled), for at least WARMUP: the GPU drops its clocks while a case is
// prepared on the host, and the 3090 takes ~370 ms of work to raise them (its first case read 30x slow), then samples
const WARMUP_CALLS: usize = 3;
const WARMUP: std::time::Duration = std::time::Duration::from_millis(500);
const SAMPLES: usize = 7;
const CALLS_PER_SAMPLE: usize = 10;
// the CUDA probes: a read past the caches and a matmul big enough to saturate the matrix units
const PROBE_READ_BYTES: usize = 1 << 30;
const PROBE_MATMUL: usize = 8192;
// the kernels a row names, by GPU time
const KERNELS_SHOWN: usize = 3;
const NS_PER_US: f64 = 1e3;

type Prepared = Box<dyn Fn() -> Result<Tensor>>;
type Prepare = dyn Fn(&Device) -> Result<Prepared>;

/// One timed op: `prepare` builds its weights and inputs on a device (untimed) and returns the call that is timed.
pub struct SpeedCase {
    pub name: String,
    pub dtype: DType,
    /// Multiply-adds a call does, bound by the matrix unit for its activation dtype (BF16's, else F16's).
    pub macs: f64,
    /// Bytes a call must read or write at least once.
    pub bytes: f64,
    prepare: Arc<Prepare>,
}

impl SpeedCase {
    pub fn new(
        name: impl Into<String>,
        dtype: DType,
        macs: f64,
        bytes: f64,
        prepare: impl Fn(&Device) -> Result<Prepared> + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            dtype,
            macs,
            bytes,
            prepare: Arc::new(prepare),
        }
    }
}

/// A device's peaks: bytes it reads a nanosecond (GB/s) and its half-precision matrix rates into f32, in TFLOPS.
#[derive(Clone, Debug)]
pub struct Peaks {
    pub read_gbps: f64,
    pub f16_tflops: f64,
    pub bf16_tflops: f64,
}

impl Peaks {
    // (bound in ns, whether memory bounds it)
    fn bound(&self, case: &SpeedCase) -> (f64, bool) {
        let tflops = if case.dtype == DType::BF16 {
            self.bf16_tflops
        } else {
            self.f16_tflops
        };
        let memory = case.bytes / self.read_gbps;
        let compute = 2.0 * case.macs / (tflops * NS_PER_US);
        (memory.max(compute), memory >= compute)
    }
}

/// One case's timing: GPU nanoseconds a call, and on Vulkan each kernel's share of them.
pub struct SpeedRow {
    pub name: String,
    pub dtype: DType,
    pub result: std::result::Result<Timed, String>,
    pub bound_ns: f64,
    pub memory_bound: bool,
}

pub struct Timed {
    pub ns: f64,
    pub kernels: Vec<(&'static str, f64)>,
}

/// The kit's profile is read where the device was opened with it on: call before opening a Vulkan device.
pub fn enable_vulkan_profile() {
    #[cfg(feature = "vulkan")]
    // SAFETY: called before the test opens a device or starts threads that read the environment
    unsafe {
        std::env::set_var(inference_vulkan::kit::PROFILE_ENV, "1")
    };
}

/// The device's peaks: the Vulkan kit's roofline, or on CUDA a timed 1 GiB copy and 8192-cubed matmuls.
pub fn peaks(device: &Device) -> Result<Peaks> {
    #[cfg(feature = "vulkan")]
    if let Ok(d) = device.as_vulkan_device() {
        use inference_vulkan::kit::{Bench, Element, Unit};
        let roofline = Bench::new(d.context().device())
            .and_then(|bench| bench.roofline())
            .map_err(crate::Error::wrap)?;
        let matrix = |operand| {
            roofline
                .matrix_peak(Unit::Matrix {
                    operand,
                    accumulator: Element::F32,
                })
                .or(roofline.f16_fma_tflops)
                .unwrap_or(roofline.fma_tflops)
        };
        return Ok(Peaks {
            read_gbps: roofline.read_gbps,
            f16_tflops: matrix(Element::F16),
            bf16_tflops: matrix(Element::Bf16),
        });
    }
    // a device-to-device copy reads and writes each byte; a reduction's kernel, not the memory, would bound a sum
    let read = Tensor::zeros(PROBE_READ_BYTES / 4, DType::F32, device)?;
    let copy_ns = time(device, &|| read.copy())?.ns;
    let rate = |dtype: DType| -> Result<f64> {
        let a = Tensor::zeros((PROBE_MATMUL, PROBE_MATMUL), dtype, device)?;
        let ns = time(device, &|| a.matmul(&a))?.ns;
        Ok(2.0 * (PROBE_MATMUL as f64).powi(3) / ns / NS_PER_US)
    };
    Ok(Peaks {
        read_gbps: 2.0 * PROBE_READ_BYTES as f64 / copy_ns,
        f16_tflops: rate(DType::F16)?,
        bf16_tflops: rate(DType::BF16)?,
    })
}

// GPU nanoseconds a call of `f`: the median sample's, each sample `CALLS_PER_SAMPLE` calls
fn time(device: &Device, f: &dyn Fn() -> Result<Tensor>) -> Result<Timed> {
    let start = std::time::Instant::now();
    let mut calls = 0;
    while calls < WARMUP_CALLS || start.elapsed() < WARMUP {
        f()?;
        // each call finished before the next, so the time is the GPU's work rather than the host's queueing
        device.synchronize()?;
        calls += 1;
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    // filled from the Vulkan kit's profile alone
    #[cfg_attr(not(feature = "vulkan"), allow(unused_mut))]
    let mut kernels = std::collections::HashMap::<&'static str, f64>::new();
    #[cfg(feature = "vulkan")]
    if let Ok(d) = device.as_vulkan_device() {
        let kit = d.context().device();
        kit.take_profile().map_err(crate::Error::wrap)?;
        for _ in 0..SAMPLES {
            for _ in 0..CALLS_PER_SAMPLE {
                f()?;
            }
            let profile = kit.take_profile().map_err(crate::Error::wrap)?;
            if profile.is_empty() {
                crate::bail!(
                    "the Vulkan device was opened without the kit's profile (enable_vulkan_profile)"
                );
            }
            let mut ns = 0.0;
            for (name, _, kernel_ns) in profile {
                ns += kernel_ns;
                *kernels.entry(name).or_default() += kernel_ns;
            }
            samples.push(ns / CALLS_PER_SAMPLE as f64);
        }
    }
    #[cfg(feature = "cuda")]
    if let Ok(d) = device.as_cuda_device() {
        use crate::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
        let stream = d.cuda_stream();
        for _ in 0..SAMPLES {
            let start = stream
                .record_event(Some(CU_EVENT_DEFAULT))
                .map_err(crate::Error::wrap)?;
            for _ in 0..CALLS_PER_SAMPLE {
                f()?;
            }
            let end = stream
                .record_event(Some(CU_EVENT_DEFAULT))
                .map_err(crate::Error::wrap)?;
            end.synchronize().map_err(crate::Error::wrap)?;
            let ms = start.elapsed_ms(&end).map_err(crate::Error::wrap)?;
            samples.push(f64::from(ms) * 1e6 / CALLS_PER_SAMPLE as f64);
        }
    }
    if samples.is_empty() {
        crate::bail!("the speed column times CUDA and Vulkan devices only");
    }
    samples.sort_by(f64::total_cmp);
    let calls = (SAMPLES * CALLS_PER_SAMPLE) as f64;
    let mut kernels: Vec<_> = kernels.into_iter().map(|(k, ns)| (k, ns / calls)).collect();
    kernels.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok(Timed {
        ns: samples[SAMPLES / 2],
        kernels,
    })
}

/// Returns whether `name` passes the optional comma-separated `INFERENCE_OP_MATRIX_SPEED_FILTER`.
pub fn matches_filter(name: &str) -> bool {
    let Ok(filter) = std::env::var(FILTER_ENV) else {
        return true;
    };
    filter
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .any(|part| name.contains(part))
}

/// Times each case on `device` against `peaks`; a case that fails to build or run is a row with its error.
pub fn speed_sweep(device: &Device, peaks: &Peaks, cases: &[SpeedCase]) -> Vec<SpeedRow> {
    cases
        .iter()
        .filter(|case| matches_filter(&case.name))
        .map(|case| {
            let (bound_ns, memory_bound) = peaks.bound(case);
            let result = (case.prepare)(device)
                .and_then(|call| time(device, &*call))
                .map_err(|e| format!("{e:#}").replace('\n', " | "));
            SpeedRow {
                name: case.name.clone(),
                dtype: case.dtype,
                result,
                bound_ns,
                memory_bound,
            }
        })
        .collect()
}

/// The rows as a markdown table, sorted by the time each loses to its bound, after a line of the peaks.
pub fn speed_table(backend: &str, peaks: &Peaks, rows: &[SpeedRow]) -> String {
    let mut sorted: Vec<&SpeedRow> = rows.iter().collect();
    let lost = |row: &SpeedRow| match &row.result {
        Ok(t) => t.ns - row.bound_ns,
        Err(_) => f64::INFINITY,
    };
    sorted.sort_by(|a, b| lost(b).total_cmp(&lost(a)));
    let mut out = format!(
        "{backend}: read {:.0} GB/s, F16 matrix {:.1} TFLOPS, BF16 matrix {:.1} TFLOPS\n\n\
         | case | dtype | us | bound us | bound by | of bound | kernels |\n|---|---|---|---|---|---|---|\n",
        peaks.read_gbps, peaks.f16_tflops, peaks.bf16_tflops
    );
    for row in sorted {
        let limit = if row.memory_bound {
            "memory"
        } else {
            "compute"
        };
        let bound = row.bound_ns / NS_PER_US;
        let dtype = format!("{:?}", row.dtype).to_lowercase();
        match &row.result {
            Ok(t) => {
                let kernels = t
                    .kernels
                    .iter()
                    .take(KERNELS_SHOWN)
                    .map(|(k, ns)| format!("{k} {:.0}%", 100.0 * ns / t.ns.max(f64::MIN_POSITIVE)))
                    .collect::<Vec<_>>()
                    .join(", ");
                out += &format!(
                    "| {} | {dtype} | {:.1} | {bound:.1} | {limit} | {:.0}% | {kernels} |\n",
                    row.name,
                    t.ns / NS_PER_US,
                    100.0 * row.bound_ns / t.ns
                );
            }
            Err(e) => {
                out += &format!(
                    "| {} | {dtype} | error | {bound:.1} | {limit} | | {e} |\n",
                    row.name
                )
            }
        }
    }
    out
}

/// Prints the table, and writes it where [`TABLE_ENV`] says.
pub fn report(backend: &str, peaks: &Peaks, rows: &[SpeedRow]) {
    let table = speed_table(backend, peaks, rows);
    println!("{table}");
    if let Some(path) = std::env::var_os(TABLE_ENV) {
        std::fs::write(&path, &table).unwrap_or_else(|e| panic!("writing {path:?}: {e}"));
    }
}

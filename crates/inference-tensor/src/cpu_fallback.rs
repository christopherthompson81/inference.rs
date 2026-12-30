//! Work a GPU's ops do on the CPU, counted by op for the gap lists. Vulkan's fallbacks name themselves; Metal's are its
//! buffer reads inside a [`ForwardScope`], each named after the function that asked for it.

use std::cell::Cell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::Mutex;
#[cfg(feature = "metal")]
use std::sync::atomic::{AtomicBool, Ordering};

use crate::DType;

static CPU_FALLBACKS: Mutex<Option<HashMap<(&'static str, DType), u64>>> = Mutex::new(None);

/// An op a GPU device ran on the CPU over host copies of its inputs, and how many times this process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuFallback {
    pub op: &'static str,
    pub dtype: DType,
    pub count: u64,
}

/// Set to print where each (op, dtype) first takes a host round trip: the calling frames above inference-tensor.
pub const TRACE_FALLBACKS_ENV: &str = "INFERENCE_VULKAN_TRACE_FALLBACKS";
// the calling frames a trace prints
const TRACE_FRAMES: usize = 6;

/// Counts a host round trip a GPU op took for `dtype`; crates above this one call it for their own.
pub fn note_cpu_fallback(op: &'static str, dtype: DType) {
    let mut counts = CPU_FALLBACKS.lock().unwrap_or_else(|e| e.into_inner());
    let count = counts
        .get_or_insert_with(HashMap::new)
        .entry((op, dtype))
        .or_insert(0);
    *count += 1;
    if *count == 1 && std::env::var_os(TRACE_FALLBACKS_ENV).is_some() {
        eprintln!("host round trip: {op} {dtype:?}\n{}", callers());
    }
}

// the backtrace's frames from the first one outside this crate and the std it calls through
fn callers() -> String {
    let trace = std::backtrace::Backtrace::force_capture().to_string();
    let lines: Vec<&str> = trace.lines().collect();
    let ours = |l: &str| {
        l.contains("inference-tensor/src") || l.contains("/rustc/") || l.contains("backtrace")
    };
    let first = lines
        .iter()
        .position(|l| l.trim_start().starts_with("at ") && !ours(l))
        .unwrap_or(0);
    lines[first.saturating_sub(1)..]
        .chunks(2)
        .take(TRACE_FRAMES)
        .flatten()
        .copied()
        .collect::<Vec<_>>()
        .join("\n")
}

/// The host round trips so far, by op and input dtype: each is a missing kernel for that input.
pub fn cpu_fallbacks() -> Vec<CpuFallback> {
    let counts = CPU_FALLBACKS.lock().unwrap_or_else(|e| e.into_inner());
    let mut out: Vec<CpuFallback> = counts
        .iter()
        .flatten()
        .map(|(&(op, dtype), &count)| CpuFallback { op, dtype, count })
        .collect();
    out.sort_by_key(|f| (f.op, f.dtype.as_str()));
    out
}

thread_local! {
    static FORWARDS: Cell<usize> = const { Cell::new(0) };
}

/// Marks the calling thread as inside a model's forward (or a drafter's, or one op's) until dropped.
pub struct ForwardScope(PhantomData<*const ()>);

impl ForwardScope {
    pub fn enter() -> Self {
        FORWARDS.set(FORWARDS.get() + 1);
        Self(PhantomData)
    }

    pub fn on_this_thread() -> bool {
        FORWARDS.get() > 0
    }

    /// Runs `f` outside the forward: a generation loop reading what its model answered, to sample or to return.
    pub fn outside<T>(f: impl FnOnce() -> T) -> T {
        struct Restore(usize);
        impl Drop for Restore {
            fn drop(&mut self) {
                FORWARDS.set(self.0);
            }
        }
        let _restore = Restore(FORWARDS.replace(0));
        f()
    }
}

impl Drop for ForwardScope {
    fn drop(&mut self) {
        FORWARDS.set(FORWARDS.get() - 1);
    }
}

#[cfg(feature = "metal")]
static COUNT_READS: AtomicBool = AtomicBool::new(false);
// the calls a read goes through below the function that asked for it
#[cfg(feature = "metal")]
const READ_CALLS: &[&str] = &[
    "cpu_elements",
    "to_cpu",
    "to_cpu_storage",
    "to_device",
    "to_scalar",
    "to_vec0",
    "to_vec1",
    "to_vec2",
    "to_vec3",
    "note_host_read",
    "reader",
];

/// Counts every host read a forward makes from now on; off by default, since naming one takes a backtrace.
#[cfg(feature = "metal")]
pub fn count_host_reads() {
    COUNT_READS.store(true, Ordering::Relaxed);
}

/// Counts a GPU buffer read into host memory, where the calling thread is in a forward.
#[cfg(feature = "metal")]
pub(crate) fn note_host_read(dtype: DType) {
    if COUNT_READS.load(Ordering::Relaxed) && ForwardScope::on_this_thread() {
        note_cpu_fallback(interned(reader()), dtype);
    }
}

// a gap list's names are static, as an op's own are
#[cfg(feature = "metal")]
fn interned(name: String) -> &'static str {
    static NAMES: Mutex<std::collections::BTreeSet<&'static str>> =
        Mutex::new(std::collections::BTreeSet::new());
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(known) = names.get(name.as_str()) {
        return known;
    }
    let name: &'static str = name.leak();
    names.insert(name);
    name
}

// the innermost function of ours past the read's own calls
#[cfg(feature = "metal")]
fn reader() -> String {
    let trace = std::backtrace::Backtrace::force_capture().to_string();
    named_reader(&trace).unwrap_or_else(|| "host_read".to_string())
}

// an inlined frame has only the function's bare name, so its module comes from the file
#[cfg(feature = "metal")]
fn named_reader(trace: &str) -> Option<String> {
    let mut symbol = "";
    for line in trace.lines().map(str::trim_start) {
        let Some(at) = line.strip_prefix("at ") else {
            symbol = line.split_once(": ").map_or("", |(_, symbol)| symbol);
            continue;
        };
        let file = at.split(".rs:").next().unwrap_or_default();
        let function = function(symbol);
        if (file.starts_with("./") || file.contains("/crates/inference"))
            && !function.starts_with('{')
            && !READ_CALLS.contains(&function.as_str())
        {
            let module = file.trim_end_matches("/mod").rsplit('/').next()?;
            return Some(format!("{module}::{function}"));
        }
    }
    None
}

// a symbol's last segment, without its generic arguments
#[cfg(feature = "metal")]
fn function(symbol: &str) -> String {
    let mut depth = 0usize;
    let path: String = symbol
        .chars()
        .filter(|c| {
            depth += usize::from(*c == '<');
            let kept = depth == 0;
            depth = depth.saturating_sub(usize::from(*c == '>'));
            kept
        })
        .collect();
    let is_hash = |s: &str| {
        s.len() == 17 && s.starts_with('h') && s[1..].bytes().all(|b| b.is_ascii_hexdigit())
    };
    path.split("::")
        .filter(|s| !s.is_empty() && !is_hash(s))
        .last()
        .unwrap_or_default()
        .to_string()
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::*;
    use crate::op_matrix::{Case, Entry, Inputs, sweep, sweep_models};
    use crate::{Device, Result, Tensor};

    const DIMS: [usize; 2] = [4, 8];

    fn negated_on_the_host(x: &Tensor) -> Result<Tensor> {
        let values = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let negated: Vec<f32> = values.iter().map(|v| -v).collect();
        Tensor::from_vec(negated, x.shape(), x.device())?.to_dtype(x.dtype())
    }

    fn gaps(
        sweep: fn(&Device, &[Case]) -> Vec<Entry>,
        run: impl Fn(&Inputs) -> Result<Tensor> + Send + Sync + 'static,
    ) -> Vec<String> {
        let Ok(device) = Device::new_metal(0) else {
            return Vec::new();
        };
        sweep(&device, &[Case::new("negate", run)])
            .iter()
            .filter_map(Entry::gap)
            .collect()
    }

    fn host_gaps() -> Vec<String> {
        if Device::new_metal(0).is_err() {
            return Vec::new();
        }
        ["f32", "bf16", "f16"]
            .map(|dtype| format!("negate {dtype} cpu:cpu_fallback::negated_on_the_host"))
            .to_vec()
    }

    #[test]
    fn a_metal_op_with_a_host_step_is_a_gap() {
        let found = gaps(sweep, |i| negated_on_the_host(&i.x(&DIMS, 1)?));
        assert_eq!(found, host_gaps());
    }

    #[test]
    fn a_metal_op_that_stays_on_the_gpu_is_not() {
        let found = gaps(sweep, |i| {
            // a case's own check reads its layer back
            ForwardScope::outside(|| negated_on_the_host(&i.x(&DIMS, 2)?))?;
            i.x(&DIMS, 1)?.neg()
        });
        assert_eq!(found, Vec::<String>::new());
    }

    #[test]
    fn a_metal_models_reads_count_only_in_its_forward() {
        let outside = gaps(sweep_models, |i| {
            let x = negated_on_the_host(&i.x(&DIMS, 1)?)?;
            i.forward(|| x.neg())?.to_device(&Device::Cpu)
        });
        assert_eq!(outside, Vec::<String>::new());
        let inside = gaps(sweep_models, |i| {
            let x = i.x(&DIMS, 1)?;
            i.forward(|| negated_on_the_host(&x))?
                .to_device(&Device::Cpu)
        });
        assert_eq!(inside, host_gaps());
    }

    #[test]
    fn a_read_is_named_by_its_function() {
        const TRACE: &str = "   6: to_cpu<f32>
             at ./src/metal_backend/mod.rs:2253:9
   7: inference_tensor::tensor::Tensor::to_vec1::<f32>::h0123456789abcdef
             at /repo/crates/inference-tensor/src/tensor.rs:1771:32
   8: {closure#0}
             at /repo/crates/inference-nn/src/moe/experts/mod.rs:70:5
   9: map<u32, u32>
             at /rustc/4fe8/library/core/src/option.rs:1:1
  10: <inference_nn::moe::experts::MoEExperts as inference_nn::moe::Forward<f32>>::route
             at /repo/crates/inference-nn/src/moe/experts/mod.rs:72:5";
        assert_eq!(named_reader(TRACE).as_deref(), Some("experts::route"));
    }
}

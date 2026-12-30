//! The op matrix: each case run on one backend in each activation dtype against the CPU's F32 result over the same
//! rounded inputs, each entry classified, and the entries that are not native compared with a committed gap list, so a
//! new gap and a closed one both fail until the list is updated (docs/investigations/backend_coverage_sweep_investigation.md).

use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, OnceLock};

use crate::cpu_fallback::{CpuFallback, ForwardScope};
use crate::{DType, Device, Result, Tensor};

#[cfg(test)]
mod cases;
pub mod speed;

/// Set to rewrite the gap list from this run instead of comparing against it.
pub const UPDATE_ENV: &str = "INFERENCE_OP_MATRIX_UPDATE";
pub const LIMITS_UPDATE_ENV: &str = "INFERENCE_MATRIX_LIMITS_UPDATE";
/// Margin around a limit when comparing with a gap list: a new `off` gap fails only above
/// `HYSTERESIS_FACTOR * limit`, and a listed `off` gap closes only below `limit / HYSTERESIS_FACTOR`.
pub const HYSTERESIS_FACTOR: f32 = 1.5;

/// The activation dtypes a float case runs in.
pub const FLOATS: &[DType] = &[DType::F32, DType::BF16, DType::F16];

// largest RMS error of a row over its RMS: F32 allows f32 matmuls rounded to f16 on matrix cores, BF16 a bf16 rounding
// a step of a composed op (softmax over a non-last dim takes four), F16 its output's rounding and f32 sums
const F32_TOLERANCE: f32 = 2e-3;
const BF16_TOLERANCE: f32 = 1.5e-2;
const F16_TOLERANCE: f32 = 2e-3;
// a row's RMS counts as at least this share of the whole output's
const ROW_RMS_FLOOR: f32 = 0.25;
// an error message's share of the table
const DETAIL_CHARS: usize = 240;
// pipelines that convert between dtypes: a case dispatching one around its kernel runs in F32
const CONVERSION_KERNELS: &[&str] = &["convert", "widen"];
// the first line of a written gap list
const GAP_LIST_HEADER: &str = "# case dtype gaps (error, off, cpu:ops, widened:kernels); written with INFERENCE_OP_MATRIX_UPDATE=1";
// distinct values a row of `Inputs::distinct` takes, exact in bf16 and f16
const DISTINCT_LEVELS: usize = 256;

/// The inputs of one run: values rounded to the dtype under test, held in the dtype the op runs in.
pub struct Inputs<'a> {
    device: &'a Device,
    dtype: DType,
    round: DType,
    reference: bool,
}

impl Inputs<'_> {
    /// Whether this run is the CPU F32 reference, where a case may compute the exact product its kernels approximate.
    pub fn is_reference(&self) -> bool {
        self.reference
    }

    pub fn device(&self) -> &Device {
        self.device
    }

    /// The dtype the op runs in (F32 for the reference).
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The activation dtype inputs are rounded to (matches `dtype()` off the reference).
    pub fn round_dtype(&self) -> DType {
        self.round
    }

    /// These inputs held in `dtype` (still rounded to the dtype under test), for an operand a model keeps in its own
    /// dtype whatever the activations' (a router's F32 weights).
    pub fn held_in(&self, dtype: DType) -> Inputs<'_> {
        Inputs { dtype, ..*self }
    }

    /// Runs a model case's forward, whose GPU reads count.
    pub fn forward<T>(&self, forward: impl FnOnce() -> T) -> T {
        let _forward = ForwardScope::enter();
        forward()
    }

    /// `values` rounded to the dtype under test and held in the run's dtype, on its device.
    pub fn tensor(&self, values: Vec<f32>, dims: &[usize]) -> Result<Tensor> {
        Tensor::from_vec(values, dims, &Device::Cpu)?
            .to_dtype(self.round)?
            .to_dtype(self.dtype)?
            .to_device(self.device)
    }

    /// Values spread over [-1, 1), a different spread per seed.
    pub fn x(&self, dims: &[usize], seed: u64) -> Result<Tensor> {
        let n = dims.iter().product();
        self.tensor(spread(n, seed), dims)
    }

    /// Values over [0.1, 2), for logs, roots, reciprocals and divisors.
    pub fn positive(&self, dims: &[usize], seed: u64) -> Result<Tensor> {
        let n = dims.iter().product();
        self.tensor((0..n).map(|i| 0.1 + 1.9 * unit(seed, i)).collect(), dims)
    }

    /// Distinct values within each last-dim row of up to 256 (exact in every float dtype), for ops whose output is an
    /// index or an order, where a tie would let backends answer differently.
    pub fn distinct(&self, dims: &[usize], seed: u64) -> Result<Tensor> {
        let width = *dims.last().unwrap_or(&1);
        assert!(
            width <= DISTINCT_LEVELS,
            "a row of {width} cannot be distinct"
        );
        let n: usize = dims.iter().product();
        let mut values = Vec::with_capacity(n);
        for row in 0..n / width.max(1) {
            let mut levels: Vec<usize> = (0..DISTINCT_LEVELS).collect();
            for i in (1..DISTINCT_LEVELS).rev() {
                levels.swap(
                    i,
                    (unit(seed ^ row as u64, i) * (i + 1) as f32) as usize % (i + 1),
                );
            }
            values.extend(levels[..width].iter().map(|&l| l as f32 / 128.0 - 1.0));
        }
        self.tensor(values, dims)
    }

    /// U32 indices below `below`.
    pub fn ids(&self, dims: &[usize], below: u32, seed: u64) -> Result<Tensor> {
        let n = dims.iter().product();
        let ids: Vec<u32> = (0..n)
            .map(|i| (unit(seed, i) * below as f32) as u32 % below)
            .collect();
        Tensor::from_vec(ids, dims, &Device::Cpu)?.to_device(self.device)
    }

    /// A U8 mask, about half set.
    pub fn mask(&self, dims: &[usize], seed: u64) -> Result<Tensor> {
        let n = dims.iter().product();
        let mask: Vec<u8> = (0..n).map(|i| u8::from(unit(seed, i) < 0.5)).collect();
        Tensor::from_vec(mask, dims, &Device::Cpu)?.to_device(self.device)
    }
}

/// `n` values spread over [-1, 1) as [`Inputs::x`] spreads them, for weights a case builds once.
pub fn spread(n: usize, seed: u64) -> Vec<f32> {
    (0..n).map(|i| unit(seed, i) * 2.0 - 1.0).collect()
}

/// The device's vendor as a gap list names it (`nvidia`), or the backend's name off Vulkan.
pub fn vendor(device: &Device) -> String {
    #[cfg(feature = "vulkan")]
    if let Ok(d) = device.as_vulkan_device() {
        let name = d.context().device_name();
        return name
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .to_lowercase();
    }
    format!("{:?}", device.location()).to_lowercase()
}

// a deterministic value in [0, 1) for (seed, i)
fn unit(seed: u64, i: usize) -> f32 {
    let mut z =
        seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

/// One op at one set of shapes.
type Run = Arc<dyn Fn(&Inputs) -> Result<Tensor> + Send + Sync>;

#[derive(Clone)]
pub struct Case {
    pub name: String,
    pub dtypes: &'static [DType],
    pub run: Run,
    /// The largest RMS error of a row over its RMS this case allows in place of its dtype's.
    pub tolerance: Option<f32>,
    /// Per dtype, in place of `tolerance`.
    pub dtype_tolerances: Vec<(DType, f32)>,
    /// Whether the op is a conversion, so conversion kernels are its own and not a widening around it.
    pub converts: bool,
    reference_cache: Option<Arc<OnceLock<Tensor>>>,
    cpu_f32_is_reference: bool,
}

impl Case {
    pub fn new(
        name: impl Into<String>,
        run: impl Fn(&Inputs) -> Result<Tensor> + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            dtypes: FLOATS,
            run: Arc::new(run),
            tolerance: None,
            dtype_tolerances: Vec::new(),
            converts: false,
            reference_cache: None,
            cpu_f32_is_reference: false,
        }
    }

    /// Marks the CPU F32 reference as independent of input rounding and identical to running on CPU in F32.
    pub fn fixed_reference(mut self) -> Self {
        self.reference_cache = Some(Arc::new(OnceLock::new()));
        self.cpu_f32_is_reference = true;
        self
    }

    /// Uses a fixed reference tensor instead of invoking the case with `is_reference() == true`.
    pub fn with_constant_reference(mut self, reference: Tensor) -> Self {
        let cell = OnceLock::new();
        let _ = cell.set(reference);
        self.reference_cache = Some(Arc::new(cell));
        self.cpu_f32_is_reference = false;
        self
    }

    /// Reuses another case's cached reference while still running this case on CPU in F32.
    pub fn share_reference_from(mut self, other: &Case) -> Self {
        self.reference_cache = other.reference_cache.clone();
        self.cpu_f32_is_reference = false;
        self
    }

    /// Whether this case computes a reusable CPU F32 reference via [`Case::fixed_reference`].
    pub fn has_cpu_f32_reference(&self) -> bool {
        self.cpu_f32_is_reference
    }

    pub fn with_tolerance(self, tolerance: f32) -> Self {
        Self {
            tolerance: Some(tolerance),
            ..self
        }
    }

    pub fn with_dtype_tolerance(mut self, dtype: DType, tolerance: f32) -> Self {
        self.dtype_tolerances.push((dtype, tolerance));
        self
    }

    pub fn tolerance_for(&self, dtype: DType) -> f32 {
        self.dtype_tolerances
            .iter()
            .find(|(d, _)| *d == dtype)
            .map(|(_, t)| *t)
            .or(self.tolerance)
            .unwrap_or_else(|| tolerance(dtype))
    }

    pub fn converting(self) -> Self {
        Self {
            converts: true,
            ..self
        }
    }
}

/// How one case ran in one dtype.
#[derive(Debug, Default)]
pub struct Entry {
    pub case: String,
    pub dtype: Option<DType>,
    pub error: Option<String>,
    /// The largest RMS error of a row over its RMS, where past the dtype's tolerance (or a differing shape or index).
    pub off: Option<f32>,
    /// The error measured (as `off`), past tolerance or not.
    pub measured: Option<f32>,
    /// The tolerance `measured` was compared against, for hysteresis in [`check_gaps`].
    pub tolerance: Option<f32>,
    /// Ops that ran on the CPU over host copies, or read the GPU mid-forward, and how many times.
    pub cpu: BTreeMap<&'static str, u64>,
    /// Conversion kernels around the op's kernel.
    pub widened: BTreeSet<&'static str>,
    /// Every kernel dispatched (Vulkan), for the table.
    pub kernels: BTreeSet<&'static str>,
}

impl Entry {
    fn gap_with_off(&self, off: bool) -> Option<String> {
        let mut tags = Vec::new();
        if self.error.is_some() {
            tags.push("error".to_string());
        }
        if off {
            tags.push("off".to_string());
        }
        if !self.cpu.is_empty() {
            tags.push(format!(
                "cpu:{}",
                self.cpu.keys().copied().collect::<Vec<_>>().join(",")
            ));
        }
        if !self.widened.is_empty() {
            tags.push(format!(
                "widened:{}",
                self.widened.iter().copied().collect::<Vec<_>>().join(",")
            ));
        }
        let dtype = self.dtype.map_or("-", |d| d.as_str());
        (!tags.is_empty()).then(|| format!("{} {} {}", self.case, dtype, tags.join(" ")))
    }

    /// The entry's gap-list line, or `None` where it ran natively and within tolerance.
    pub fn gap(&self) -> Option<String> {
        self.gap_with_off(self.off.is_some())
    }
}

/// Whether the CPU's gemm sums f16 products in f16 (an ARM CPU with FP16; f32 elsewhere, and on the exact path).
pub fn cpu_gemm_sums_in_f16() -> bool {
    crate::cpu::features::get().fp16 && !crate::quantized::cpu_exact()
}

fn tolerance(dtype: DType) -> f32 {
    match dtype {
        DType::BF16 => BF16_TOLERANCE,
        DType::F16 => F16_TOLERANCE,
        _ => F32_TOLERANCE,
    }
}

fn values(t: &Tensor) -> Result<Vec<f32>> {
    t.to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1()
}

fn rms(values: &[f32]) -> f32 {
    (values.iter().map(|v| v * v).sum::<f32>() / values.len().max(1) as f32).sqrt()
}

// the largest RMS error of a row (along the last dim) over that row's RMS, floored at a share of the whole output's so
// a near-zero row doesn't divide by nothing; infinite for a differing shape, a wrong index or a NaN, the reference's
// included: a row that is NaN on both sides compares nothing. RMS, not the worst value: int8 activation blocks put a
// long row's worst value several times its RMS error out
fn error(got: &Tensor, want: &Tensor) -> Result<f32> {
    if got.dims() != want.dims() {
        return Ok(f32::INFINITY);
    }
    let (g, w) = (values(got)?, values(want)?);
    if !want.dtype().is_float() {
        return Ok(if g == w { 0.0 } else { f32::INFINITY });
    }
    let floor = (rms(&w) * ROW_RMS_FLOOR).max(f32::MIN_POSITIVE);
    let width = want.dims().last().copied().unwrap_or(1).max(1);
    let mut worst = 0f32;
    for (g, w) in g.chunks(width).zip(w.chunks(width)) {
        if g.iter().chain(w).any(|v| v.is_nan()) {
            return Ok(f32::INFINITY);
        }
        let diff: Vec<f32> = g.iter().zip(w).map(|(g, w)| g - w).collect();
        worst = worst.max(rms(&diff) / rms(w).max(floor));
    }
    Ok(worst)
}

fn fallback_counts(device: &Device) -> Vec<CpuFallback> {
    #[cfg(feature = "metal")]
    if device.is_metal() {
        crate::cpu_fallback::count_host_reads();
    }
    let _ = device;
    crate::cpu_fallback::cpu_fallbacks()
}

#[cfg(feature = "vulkan")]
type Dispatches = Option<inference_vulkan::kit::DispatchCount>;
#[cfg(not(feature = "vulkan"))]
type Dispatches = Option<()>;

fn count_dispatches(device: &Device) -> Dispatches {
    #[cfg(feature = "vulkan")]
    return device
        .is_vulkan()
        .then(inference_vulkan::kit::count_dispatches);
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = device;
        None
    }
}

fn dispatched(count: &Dispatches) -> BTreeSet<&'static str> {
    #[cfg(feature = "vulkan")]
    return count
        .iter()
        .flat_map(|c| c.counts())
        .map(|(name, _)| name)
        .collect();
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = count;
        BTreeSet::new()
    }
}

fn conversions(kernels: &BTreeSet<&'static str>) -> BTreeSet<&'static str> {
    kernels
        .iter()
        .copied()
        .filter(|k| CONVERSION_KERNELS.iter().any(|c| k.starts_with(c)))
        .collect()
}

// `f32_conversions`: the conversions the case's F32 run dispatched (a matrix-core kernel's f16 operands, say), which a
// 16-bit run converting as many times does in place of, not besides
fn run_one(
    case: &Case,
    device: &Device,
    dtype: DType,
    f32_conversions: &BTreeSet<&'static str>,
    work: Work,
) -> Entry {
    let mut entry = Entry {
        case: case.name.clone(),
        dtype: Some(dtype),
        ..Entry::default()
    };
    let reference = if let Some(cell) = &case.reference_cache {
        cell.get_or_init(|| {
            (case.run)(&Inputs {
                device: &Device::Cpu,
                dtype: DType::F32,
                round: DType::F32,
                reference: true,
            })
            .unwrap_or_else(|e| panic!("{}'s F32 reference failed: {e}", case.name))
        })
        .clone()
    } else {
        (case.run)(&Inputs {
            device: &Device::Cpu,
            dtype: DType::F32,
            round: dtype,
            reference: true,
        })
        .unwrap_or_else(|e| panic!("{}'s F32 reference failed: {e}", case.name))
    };
    if device.is_cpu() && dtype == DType::F32 && case.cpu_f32_is_reference {
        match error(&reference, &reference) {
            Ok(err) => {
                let tol = case.tolerance_for(dtype);
                entry.measured = Some(err);
                entry.tolerance = Some(tol);
                if err > tol || err.is_nan() {
                    entry.off = Some(err);
                }
            }
            Err(e) => entry.error = Some(e.to_string()),
        }
        return entry;
    }
    let before = fallback_counts(device);
    let count = count_dispatches(device);
    let inputs = Inputs {
        device,
        dtype,
        round: dtype,
        reference: false,
    };
    let got = catch_unwind(AssertUnwindSafe(|| {
        let _forward = (work == Work::Op).then(ForwardScope::enter);
        let out = (case.run)(&inputs)?;
        device.synchronize()?;
        Ok::<_, crate::Error>(out)
    }));
    for after in fallback_counts(device) {
        let earlier = before
            .iter()
            .find(|b| b.op == after.op && b.dtype == after.dtype)
            .map_or(0, |b| b.count);
        if after.count > earlier {
            *entry.cpu.entry(after.op).or_default() += after.count - earlier;
        }
    }
    entry.kernels = dispatched(&count);
    let converted = conversions(&entry.kernels);
    if !case.converts && dtype != DType::F32 && converted.len() > f32_conversions.len() {
        entry.widened = converted.difference(f32_conversions).copied().collect();
    }
    match got {
        Ok(Ok(out)) => match error(&out, &reference) {
            Ok(err) => {
                let tol = case.tolerance_for(dtype);
                entry.measured = Some(err);
                entry.tolerance = Some(tol);
                if err > tol || err.is_nan() {
                    entry.off = Some(err);
                }
            }
            Err(e) => entry.error = Some(e.to_string()),
        },
        Ok(Err(e)) => entry.error = Some(e.to_string()),
        Err(_) => entry.error = Some("panicked".to_string()),
    }
    if let Some(e) = &mut entry.error {
        let lines: Vec<&str> = e.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        *e = lines.join(" | ").chars().take(DETAIL_CHARS).collect();
    }
    entry
}

// what a case's run is: one op, or a model it loads, runs and reads the results of
#[derive(Clone, Copy, PartialEq, Eq)]
enum Work {
    Op,
    Model,
}

/// Runs every case in each of its dtypes on `device` (F32 first, where a case runs in F32).
pub fn sweep(device: &Device, cases: &[Case]) -> Vec<Entry> {
    sweep_as(device, cases, Work::Op)
}

/// [`sweep`] over cases that load models: only the reads inside a forward count, which the engine marks with
/// [`ForwardScope`] and a case calling a model itself marks with [`Inputs::forward`].
pub fn sweep_models(device: &Device, cases: &[Case]) -> Vec<Entry> {
    sweep_as(device, cases, Work::Model)
}

fn sweep_as(device: &Device, cases: &[Case], work: Work) -> Vec<Entry> {
    let mut entries = Vec::new();
    for case in cases {
        let mut f32_conversions = BTreeSet::new();
        for &dtype in case.dtypes {
            let entry = run_one(case, device, dtype, &f32_conversions, work);
            if dtype == DType::F32 {
                f32_conversions = conversions(&entry.kernels);
            }
            entries.push(entry);
        }
    }
    entries
}

/// The whole table, one line an entry: status, then the kernels it dispatched.
pub fn table(entries: &[Entry]) -> String {
    let mut out = String::new();
    for e in entries {
        let dtype = e.dtype.map_or("-", |d| d.as_str());
        let status = e.gap().map_or("native".to_string(), |g| {
            g.splitn(3, ' ').nth(2).unwrap_or_default().to_string()
        });
        let detail = match (&e.error, e.measured) {
            (Some(err), _) => format!(" ({err})"),
            (None, Some(measured)) => format!(" ({measured:.1e})"),
            _ => String::new(),
        };
        let kernels = e.kernels.iter().copied().collect::<Vec<_>>().join(" ");
        let host: String = e
            .cpu
            .iter()
            .map(|(op, count)| format!(" {op} x{count}"))
            .collect();
        out.push_str(&format!(
            "{:<32} {:<5} {status}{detail}{host}  [{kernels}]\n",
            e.case, dtype
        ));
    }
    out
}

/// Recomputes each entry's `off` flag against updated per-case tolerances without re-running the sweep.
pub fn apply_tolerances(mut entries: Vec<Entry>, cases: &[Case]) -> Vec<Entry> {
    for entry in &mut entries {
        if entry.error.is_some() {
            continue;
        }
        if let (Some(dtype), Some(err)) = (entry.dtype, entry.measured)
            && let Some(case) = cases.iter().find(|c| c.name == entry.case)
        {
            let tol = case.tolerance_for(dtype);
            entry.tolerance = Some(tol);
            entry.off = (err > tol || err.is_nan()).then_some(err);
        }
    }
    entries
}

fn gap_diff<'a>(entries: &[Entry], listed: &BTreeSet<&'a str>) -> (Vec<String>, Vec<&'a str>) {
    let found: BTreeSet<String> = entries
        .iter()
        .filter_map(|entry| {
            let effective_off = if entry.error.is_some() {
                entry.off.is_some()
            } else if let (Some(err), Some(tol)) = (entry.measured, entry.tolerance) {
                let listed_with_off = entry
                    .gap_with_off(true)
                    .as_deref()
                    .is_some_and(|line| listed.contains(line));
                if listed_with_off {
                    err.is_nan() || err > tol / HYSTERESIS_FACTOR
                } else {
                    err.is_nan() || err > tol * HYSTERESIS_FACTOR
                }
            } else {
                entry.off.is_some()
            };
            entry.gap_with_off(effective_off)
        })
        .collect();
    let new = found
        .iter()
        .filter(|g| !listed.contains(g.as_str()))
        .cloned()
        .collect();
    let closed = listed
        .iter()
        .copied()
        .filter(|g| !found.contains(*g))
        .collect();
    (new, closed)
}

/// Prints the table, then compares the gaps with the list at `path` (or writes it there with [`UPDATE_ENV`] set),
/// panicking with the gaps found that the list lacks and the listed ones that closed.
pub fn check_gaps(entries: &[Entry], path: &str) {
    eprintln!("{}", table(entries));
    if std::env::var_os(UPDATE_ENV).is_some() {
        let found: Vec<String> = entries.iter().filter_map(Entry::gap).collect();
        let text = format!("{GAP_LIST_HEADER}\n{}\n", found.join("\n"));
        std::fs::write(path, text).unwrap_or_else(|e| panic!("writing {path}: {e}"));
        return;
    }
    let listed = std::fs::read_to_string(path).unwrap_or_default();
    let listed: BTreeSet<&str> = listed
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    let (new, closed) = gap_diff(entries, &listed);
    assert!(
        new.is_empty() && closed.is_empty(),
        "the gaps differ from {path} (rerun with {UPDATE_ENV}=1 to rewrite it)\nnew: {new:#?}\nclosed: {closed:#?}"
    );
}

#[cfg(test)]
mod hysteresis_tests {
    use super::*;

    fn entry(measured: f32, tolerance: f32) -> Entry {
        Entry {
            case: "foo".to_string(),
            dtype: Some(DType::BF16),
            measured: Some(measured),
            tolerance: Some(tolerance),
            off: (measured > tolerance || measured.is_nan()).then_some(measured),
            ..Entry::default()
        }
    }

    #[test]
    fn hysteresis_absorbs_small_crossings_and_catches_real_changes() {
        let empty: BTreeSet<&str> = BTreeSet::new();
        let listed: BTreeSet<&str> = BTreeSet::from(["foo bf16 off"]);

        // Unlisted: stays passing up to 1.5x limit, fails above 1.5x or on NaN.
        assert_eq!(gap_diff(&[entry(1.4, 1.0)], &empty), (vec![], vec![]));
        assert_eq!(
            gap_diff(&[entry(1.6, 1.0)], &empty),
            (vec!["foo bf16 off".to_string()], vec![])
        );
        assert_eq!(
            gap_diff(&[entry(f32::NAN, 1.0)], &empty),
            (vec!["foo bf16 off".to_string()], vec![])
        );

        // Listed: stays listed down to limit / 1.5, closes below limit / 1.5.
        assert_eq!(gap_diff(&[entry(0.7, 1.0)], &listed), (vec![], vec![]));
        assert_eq!(
            gap_diff(&[entry(0.6, 1.0)], &listed),
            (vec![], vec!["foo bf16 off"])
        );
    }
}

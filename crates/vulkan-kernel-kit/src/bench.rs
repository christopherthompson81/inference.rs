use std::sync::Arc;

use ash::vk;

use crate::{
    Buffer, Device, Element, Error, Pipeline, PipelineCache, PipelineSpec, Recorder, Result, Timer,
    Unit,
};

mod shaders {
    include!(concat!(env!("OUT_DIR"), "/shaders.rs"));
}

const WORKGROUP: u32 = 256;
// grid-stride workgroups for the bandwidth kernels: enough to fill any device, few enough to keep loops long
const STREAM_GROUPS: u32 = 8192;
const COPY_BYTES: usize = 128 << 20;
const READ_BYTES: usize = 256 << 20;
const FMA_GROUPS: u32 = 4096;
const FMA_ITERATIONS: u32 = 1024;
// independent vec4 chains per thread in fma.comp, two operations a multiply-add
const FMA_FLOPS_PER_ITERATION: f64 = (16 * 4 * 2) as f64;
// a matrix unit's peak kernel: workgroups, subgroups each, independent accumulators each, rounds
use crate::resident::{NVIDIA_SM_REGISTERS, NVIDIA_VENDOR_ID};
const MATRIX_GROUPS: u32 = 1024;
const MATRIX_SUBGROUPS: u32 = 4;
const MATRIX_ITERATIONS: u32 = 2048;
const MATRIX_CHAINS: u32 = 4;
// its operands' value: a float's products stay well inside f16 and fp8 sums over every round, an integer's in int32
const MATRIX_FLOAT_VALUE: f32 = 1.0 / 16.0;
// the kit's own shader includes (`kit_matrix_layout.glsl`), which a kernel compiled from source here may use
const KIT_INCLUDE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/include");
// a lane's elements a fragment the layout probe holds; kept in step with MAX_ELEMS in shaders/matrix/layout.comp
const MATRIX_LAYOUT_MAX_ELEMS: usize = 64;
// the layout probe's fragments: A, B and the accumulator
const MATRIX_FRAGMENTS: usize = 3;
// the int8 dot probe's dot products per iteration, four multiply-adds each, two operations each
const DOT_OPS_PER_ITERATION: f64 = (16 * 4 * 2) as f64;
// bytes each host transfer probe moves, and the host copy that times the host's own memory
const TRANSFER_BYTES: usize = 64 << 20;
const HOST_COPY_BYTES: usize = 256 << 20;
const HOST_COPY_RUNS: usize = 3;
// the matrix peak kernel's accumulators a subgroup (CHAINS in shaders/matrix/peak.comp)
const ROOFLINE_WARMUP: usize = 2;
const PEAK_ROUNDS: usize = 3;
const ROOFLINE_REPS: usize = 10;
const FLOOR_WARMUP: usize = 16;
// FMA dispatches (~4 ms each on a 3090) a warm-up step submits
const SPIN_DISPATCHES: usize = 4;
// the longest a warm-up waits for the clocks (a 3090 out of idle took 0.5-2.2 s), and how long it runs without telemetry
const WARM_UP_LIMIT: std::time::Duration = std::time::Duration::from_secs(5);
const WARM_UP_BLIND: std::time::Duration = std::time::Duration::from_millis(500);
// a sum the inputs never make, so the read and FMA kernels keep their work without writing
const NEVER: u32 = 0xdead_beef;

/// The device's measured peaks, against which a kernel's achieved rate is read: its memory, each unit multiply-adds run
/// on, and the host's side of the bus.
#[derive(Clone, Debug)]
pub struct Roofline {
    /// Bytes read plus written per second by a plain copy, in GB/s.
    pub copy_gbps: f64,
    /// Bytes read per second, in GB/s.
    pub read_gbps: f64,
    /// f32 multiply-adds, as two operations each, in TFLOP/s.
    pub fma_tflops: f64,
    /// Packed f16 multiply-adds, where the device computes in f16.
    pub f16_fma_tflops: Option<f64>,
    /// int8 dot products, two operations a multiply-add, in TOPS.
    pub dot_tops: Option<f64>,
    /// Each matrix unit the driver lists (one operand type into one accumulator type).
    pub matrix: Vec<MatrixPeak>,
    pub host: HostPeaks,
    /// The device's compute units, where its driver says ([`crate::Device::compute_units`]).
    pub compute_units: Option<u32>,
    /// Workgroups of 32 invocations a compute unit holds at once by their shared memory (bytes, workgroups), measured
    /// where the compute units are known; the smallest size's count is the unit's workgroup limit.
    pub residency: Vec<(u32, u32)>,
    /// A compute unit's invocations and 32-bit registers, where the driver says (registers: NVIDIA's 64K an SM).
    pub unit_threads: Option<u32>,
    pub unit_registers: Option<u32>,
}

/// A recorded dispatch [`Bench::replay_recorded`] could not run here: its directory, and why.
pub type Skipped = (String, String);

/// A recorded dispatch run alone ([`Bench::replay_recorded`]): its workgroups, GPU ns over the whole grid, and one
/// workgroup's alone where it has more than one. One alone near the whole grid's time is bound by its own chain; far past
/// it, the kernel strides over its grid (the one left did all the work).
#[derive(Clone)]
pub struct Replayed {
    pub recorded: crate::record::Recorded,
    pub groups: u64,
    pub ns: f64,
    pub one_ns: Option<f64>,
    /// Whether a binding landed in host memory (read over the bus, so the time isn't the model's).
    pub host: bool,
    /// Where checked ([`Bench::replay_recorded_checking_fill`]): its time with the large bindings nonzero over its time
    /// with them zeroed (medians), and the larger of the two's spread over their rounds.
    pub nonzero: Option<(f64, f64)>,
}

// the word a nonzero replay fills large bindings with: halves 1.0 and 0.5, finite as halves and as a float
const NONZERO_FILL: u32 = 0x3800_3c00;
// zeroed and nonzero timings alternated this many times each
const FILL_ROUNDS: usize = 3;
// the least change in time a nonzero fill is flagged at, whatever the zeroed rounds' spread
const FILL_MIN_CHANGE: f64 = 0.05;

impl Replayed {
    /// Its GPU ns alone times its dispatches in the run (once where no count was written).
    pub fn run_ns(&self) -> f64 {
        self.ns * self.recorded.count.max(1) as f64
    }

    /// Its time nonzero over zeroed where that moved past both `FILL_MIN_CHANGE` and the rounds' spread: a
    /// kernel whose time follows the data its large bindings hold, which a zeroed replay misstates.
    pub fn fill_sensitive(&self) -> Option<f64> {
        let (ratio, spread) = self.nonzero?;
        ((ratio - 1.0).abs() > FILL_MIN_CHANGE.max(spread)).then_some(ratio)
    }
}

/// A recorded dispatch as a candidate runs it: its bound buffers (restored), push constants and grid.
pub struct Replaying<'a> {
    pub buffers: &'a [Arc<Buffer>],
    pub push: &'a [u8],
    pub groups: [u32; 3],
}

type ReplayRun<'a> = dyn FnMut(&Recorder<'_>, &Replaying<'_>) -> Result<()> + 'a;
type CandidateRun<'a> = Box<ReplayRun<'a>>;

/// Another way to do a recorded dispatch's work over its buffers, for [`Bench::replay_against`].
pub struct Candidate<'a> {
    name: String,
    run: CandidateRun<'a>,
}

impl<'a> Candidate<'a> {
    pub fn new(
        name: impl Into<String>,
        run: impl FnMut(&Recorder<'_>, &Replaying<'_>) -> Result<()> + 'a,
    ) -> Self {
        Self {
            name: name.into(),
            run: Box::new(run),
        }
    }

    /// The recorded pipeline built from `spirv` (same bindings, push constants and grid), as from an edited shader.
    pub fn spirv(
        bench: &Bench,
        recorded: &crate::record::Recorded,
        name: impl Into<String>,
        spirv: &'static [u8],
    ) -> Result<Self> {
        Self::built(bench, recorded.spec().with_spirv(spirv), name)
    }

    /// [`Self::spirv`] with its specialization constants 0, 1, ... set to `constants`.
    pub fn specialized(
        bench: &Bench,
        recorded: &crate::record::Recorded,
        name: impl Into<String>,
        spirv: &'static [u8],
        constants: &'static [u32],
    ) -> Result<Self> {
        Self::built(
            bench,
            recorded.spec().with_spirv(spirv).constants(constants),
            name,
        )
    }

    fn built(bench: &Bench, spec: PipelineSpec, name: impl Into<String>) -> Result<Self> {
        let pipeline = bench.build(spec)?;
        Ok(Self::new(name, move |r, replaying| {
            let handles: Vec<_> = replaying.buffers.iter().map(|b| b.buffer).collect();
            pipeline.dispatch(r, &handles, replaying.push, replaying.groups);
            Ok(())
        }))
    }
}

/// What a replay's bindings past the snapshot limit hold.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fill {
    /// Zeros: safe as indices, but a weight-bound kernel's output is all zero whatever it computes.
    Zero,
    /// Finite halves and floats that differ word to word, so wrong indexing shows; as an index, out of range.
    Pattern,
}

// a pattern half: f16 exponent of 0.5 with a varying mantissa, so the word's float is small and finite too
const PATTERN_HALF: u16 = 0x3800;
const PATTERN_MANTISSA: u32 = 0x3ff;

impl Fill {
    fn bytes(self, len: usize) -> Vec<u8> {
        match self {
            Fill::Zero => vec![0; len],
            Fill::Pattern => (0..len / 2)
                .flat_map(|i| {
                    let mixed = (i as u32).wrapping_mul(0x9e37_79b9) >> 7;
                    (PATTERN_HALF | (mixed & PATTERN_MANTISSA) as u16).to_le_bytes()
                })
                .chain(std::iter::repeat_n(0, len % 2))
                .collect(),
        }
    }
}

/// A run of [`Bench::replay_against`]: its GPU time, and against the recorded pipeline's output (0 for itself) the
/// 4-byte words compared, those that differ, and the largest relative difference among those finite as floats.
#[derive(Clone, Debug)]
pub struct Against {
    pub name: String,
    pub ns: f64,
    pub words: usize,
    pub differing: usize,
    pub max_rel: f64,
}

impl std::fmt::Display for Against {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:<30} {:>9.2} us", self.name, self.ns / 1e3)?;
        if self.words > 0 {
            write!(
                f,
                ": {} of {} words differ, largest relative {:.2e}",
                self.differing, self.words, self.max_rel
            )?;
        }
        Ok(())
    }
}

// (words, words that differ, the largest relative difference of those finite as f32s)
fn compare(want: &[Vec<u8>], got: &[Vec<u8>]) -> (usize, usize, f64) {
    let (mut words, mut differing, mut max_rel) = (0, 0, 0f64);
    for (want, got) in want.iter().zip(got) {
        for (w, g) in want.as_chunks::<4>().0.iter().zip(got.as_chunks::<4>().0) {
            words += 1;
            if w == g {
                continue;
            }
            differing += 1;
            let (w, g) = (f32::from_le_bytes(*w) as f64, f32::from_le_bytes(*g) as f64);
            if w.is_finite() && g.is_finite() {
                max_rel = max_rel.max((w - g).abs() / w.abs().max(f64::MIN_POSITIVE));
            }
        }
    }
    (words, differing, max_rel)
}

impl std::fmt::Display for Replayed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let r = &self.recorded;
        write!(
            f,
            "{:<30} {:<36} {:>6}x {:>8.2} ms: {:>6} workgroups {:>9.2} us",
            r.name,
            r.label,
            r.count,
            self.run_ns() / 1e6,
            self.groups,
            self.ns / 1e3
        )?;
        if let Some(one) = self.one_ns {
            let share = one / self.ns;
            let note = if share > crate::diagnose::GRID_STRIDED {
                ": strides over its grid"
            } else if share >= crate::diagnose::CHAIN_BOUND {
                ": chain"
            } else {
                ""
            };
            write!(
                f,
                "; one alone {:.2} us ({:.0}%){note}",
                one / 1e3,
                100.0 * share
            )?;
        }
        if let Some(ratio) = self.fill_sensitive() {
            write!(
                f,
                "; nonzero data x{ratio:.2}: its time follows its data, zeroed misstates it"
            )?;
        }
        if self.host {
            write!(f, " [a binding in host memory: not the model's time]")?;
        }
        Ok(())
    }
}

/// What bounds a piece of work: its multiply-adds' time at its unit's peak and its bytes' at the read bandwidth.
#[derive(Clone, Copy, Debug)]
pub struct WorkBound {
    pub compute_ns: f64,
    pub memory_ns: f64,
    pub unit: Unit,
    pub tflops: f64,
}

impl WorkBound {
    pub fn ns(&self) -> f64 {
        self.compute_ns.max(self.memory_ns)
    }

    /// "N% of its compute bound (unit at R TFLOPS)" for work that took `ns`.
    pub fn share(&self, ns: f64) -> String {
        let limit = if self.compute_ns >= self.memory_ns {
            format!("compute bound ({} at {:.1} TFLOPS)", self.unit, self.tflops)
        } else {
            "bandwidth bound".to_owned()
        };
        format!("{:.0}% of its {limit}", 100.0 * self.ns() / ns)
    }
}

/// [`Bench::matrix_layout`]'s fragments: per lane, each element's (row, col).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixLayout {
    pub a: Vec<Vec<(u32, u32)>>,
    pub b: Vec<Vec<(u32, u32)>>,
    pub accumulator: Vec<Vec<(u32, u32)>>,
}

impl MatrixLayout {
    /// Whether every place of a `rows` x `cols` fragment is held exactly once over the lanes (a layout that replicates
    /// elements across lanes holds some more than once).
    pub fn covers(fragment: &[Vec<(u32, u32)>], rows: u32, cols: u32) -> bool {
        let mut held = vec![0u32; (rows * cols) as usize];
        for &(row, col) in fragment.iter().flatten() {
            if row >= rows || col >= cols {
                return false;
            }
            held[(row * cols + col) as usize] += 1;
        }
        held.iter().all(|&h| h == 1)
    }
}

/// A matrix unit's peak, measured on the largest shape the driver lists for it once that shape multiplied correctly.
#[derive(Clone, Debug)]
pub struct MatrixPeak {
    pub unit: Unit,
    /// m, n, k
    pub shape: [u32; 3],
    /// TFLOPS (TOPS for integers), two operations a multiply-add; or why there is none: it multiplies wrongly, or
    /// will not build (a compiler without the type, a driver that lists what it cannot run).
    pub rate: std::result::Result<f64, String>,
}

/// The host's side of the device: the bus both ways, a shader reading host memory over it, the host's own memory,
/// and the bus link.
#[derive(Clone, Debug, Default)]
pub struct HostPeaks {
    /// Copies from host memory to the device's, in GB/s.
    pub upload_gbps: f64,
    /// Copies from the device's memory to host memory, in GB/s.
    pub download_gbps: f64,
    /// A shader's reads of host memory, in GB/s: what host-resident data (K/V, offloaded weights) is read at.
    pub shader_read_gbps: f64,
    /// Bytes one host thread copies a second, in GB/s: what staging data costs the CPU.
    pub memcpy_gbps: f64,
    /// The host's hardware threads.
    pub threads: usize,
    pub link: Option<Link>,
}

/// A PCIe link: its current speed (GT/s a lane) and width, the device's top ones, and the top ones of the host port it
/// sits in (an older CPU or chipset port caps a newer GPU). A GPU idles its link slow, so the current one is read right
/// after the transfer probes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    pub gts: f64,
    pub lanes: u32,
    pub max_gts: f64,
    pub max_lanes: u32,
    pub port: Option<(f64, u32)>,
}

impl Link {
    /// GB/s a direction carries at `gts` a lane over `lanes` lanes, after line encoding.
    pub fn gbps(gts: f64, lanes: u32) -> f64 {
        // 8b/10b to PCIe 2, 128b/130b to PCIe 5, FLIT from PCIe 6
        let efficiency = if gts < 8.0 {
            0.8
        } else if gts < 64.0 {
            128.0 / 130.0
        } else {
            242.0 / 256.0
        };
        gts * efficiency / 8.0 * f64::from(lanes)
    }

    // from sysfs (Linux) at the device's PCI address
    fn read(address: [u32; 4]) -> Option<Self> {
        let [domain, bus, device, function] = address;
        let dir = format!("/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{device:02x}.{function:x}");
        let read = |file: &str| std::fs::read_to_string(format!("{dir}/{file}")).ok();
        let speed = |file: &str| read(file)?.split_whitespace().next()?.parse::<f64>().ok();
        let width = |file: &str| read(file)?.trim().parse::<u32>().ok();
        let port = std::fs::canonicalize(&dir).ok().and_then(|path| {
            let up = path.parent()?;
            let read = |file: &str| std::fs::read_to_string(up.join(file)).ok();
            let gts = read("max_link_speed")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()?;
            Some((gts, read("max_link_width")?.trim().parse().ok()?))
        });
        Some(Self {
            gts: speed("current_link_speed")?,
            lanes: width("current_link_width")?,
            max_gts: speed("max_link_speed")?,
            max_lanes: width("max_link_width")?,
            port,
        })
    }

    /// The fastest the link can train to: the slower of the device's and its port's top speeds and widths.
    pub fn top(&self) -> (f64, u32) {
        match self.port {
            Some((gts, lanes)) => (self.max_gts.min(gts), self.max_lanes.min(lanes)),
            None => (self.max_gts, self.max_lanes),
        }
    }
}

impl Roofline {
    /// The peaks a profile's planner reads kernels against, with `floor_ns` a dispatch.
    pub fn peaks(&self, floor_ns: f64) -> crate::Peaks {
        crate::Peaks {
            read_gbps: self.read_gbps,
            host_read_gbps: self.host.shader_read_gbps,
            upload_gbps: self.host.upload_gbps,
            download_gbps: self.host.download_gbps,
            fma_tflops: self.fma_tflops,
            dot_tops: self.dot_tops.unwrap_or_default(),
            matrix: self
                .matrix
                .iter()
                .filter_map(|m| m.rate.as_ref().ok().map(|&rate| (m.unit, rate)))
                .collect(),
            floor_ns,
            compute_units: self.compute_units.unwrap_or_default(),
            residency: self.residency.clone(),
            unit_threads: self.unit_threads.unwrap_or_default(),
            unit_registers: self.unit_registers.unwrap_or_default(),
        }
    }

    /// The least GPU time work of `macs` multiply-adds reading `bytes` can take, on the fastest of `units` (a sample's
    /// pipelines and their units) at this device's peaks.
    pub fn bound(&self, units: &[(&'static str, Unit)], macs: f64, bytes: f64) -> WorkBound {
        let peaks = self.peaks(0.0);
        let (unit, tflops) = units
            .iter()
            .filter_map(|&(_, unit)| peaks.compute(unit).map(|rate| (unit, rate)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((Unit::Fma, self.fma_tflops));
        WorkBound {
            compute_ns: 2.0 * macs / (tflops * 1e3),
            memory_ns: bytes / self.read_gbps,
            unit,
            tflops,
        }
    }

    /// The fastest correct matrix unit's rate, where any.
    pub fn matrix_peak(&self, unit: Unit) -> Option<f64> {
        self.matrix
            .iter()
            .find(|m| m.unit == unit)
            .and_then(|m| m.rate.as_ref().ok().copied())
    }
}

impl std::fmt::Display for Roofline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "device: read {:.0} GB/s, copy {:.0} GB/s, f32 FMA {:.1} TFLOPS",
            self.read_gbps, self.copy_gbps, self.fma_tflops
        )?;
        if let Some(rate) = self.f16_fma_tflops {
            write!(f, ", f16 FMA {rate:.1} TFLOPS")?;
        }
        if let Some(rate) = self.dot_tops {
            write!(f, ", int8 dot {rate:.1} TOPS")?;
        }
        if let Some(units) = self.compute_units {
            write!(f, ", {units} compute units")?;
        }
        if let Some(threads) = self.unit_threads {
            write!(f, " of {threads} invocations")?;
        }
        if !self.residency.is_empty() {
            let fits: Vec<String> = self
                .residency
                .iter()
                .map(|(bytes, groups)| format!("{groups} at {bytes} B"))
                .collect();
            write!(
                f,
                "; workgroups a unit by shared memory: {}",
                fits.join(", ")
            )?;
        }
        for m in &self.matrix {
            let [mm, n, k] = m.shape;
            match &m.rate {
                Ok(rate) => write!(f, "\n  {} {mm}x{n}x{k}: {rate:.1} T(FL)OPS", m.unit)?,
                Err(why) => write!(f, "\n  {} {mm}x{n}x{k}: none ({why})", m.unit)?,
            }
        }
        let h = &self.host;
        write!(
            f,
            "\nhost: upload {:.1} GB/s, download {:.1} GB/s, shader reads of host memory {:.1} GB/s, one thread copies \
             {:.1} GB/s, {} threads",
            h.upload_gbps, h.download_gbps, h.shader_read_gbps, h.memcpy_gbps, h.threads
        )?;
        if let Some(l) = h.link {
            let (gts, lanes) = l.top();
            write!(
                f,
                ", PCIe {} GT/s x{} ({:.1} GB/s a direction); the device takes {} GT/s x{}",
                l.gts,
                l.lanes,
                Link::gbps(l.gts, l.lanes),
                l.max_gts,
                l.max_lanes
            )?;
            if let Some((port_gts, port_lanes)) = l.port {
                write!(f, ", its host port {port_gts} GT/s x{port_lanes}")?;
            }
            if (gts, lanes) != (l.max_gts, l.max_lanes) {
                write!(
                    f,
                    ": the host caps it at {:.1} GB/s",
                    Link::gbps(gts, lanes)
                )?;
            }
        }
        Ok(())
    }
}

/// One timing: GPU nanoseconds, barriers and commands a repetition.
#[derive(Clone, Debug)]
pub struct Sample {
    pub ns: f64,
    pub barriers: f64,
    /// Of `barriers`, those within one repetition (its own steps' dependencies); the rest order a repetition after the
    /// one before.
    pub barriers_within: f64,
    pub commands: f64,
    /// The pipelines the repetitions dispatched, with their statistics (empty unless [`crate::STATISTICS_ENV`] is set).
    pub pipelines: Vec<crate::PipelineStatistics>,
    /// The pipelines the repetitions dispatched, with the units their multiply-adds run on.
    pub units: Vec<(&'static str, Unit)>,
}

/// Measuring on one device: GPU time per repetition of recorded work, the per-dispatch floor beneath it, and the
/// device's roofline, from built-in kernels.
// Bench::check_matrix's kernel's buffers (A, B, C)
const SHAPE_BINDINGS: usize = 3;

/// The operand types [`Bench::check_matrix_shape`] multiplies: int8 into int32, or f16 into f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixOperands {
    Int8,
    F16,
}

impl MatrixOperands {
    // the operands' and the accumulator's types
    fn elements(self) -> (Element, Element) {
        match self {
            Self::Int8 => (Element::I8, Element::I32),
            Self::F16 => (Element::F16, Element::F32),
        }
    }
}

/// What [`Bench::check_matrix_shape`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShapeCheck {
    /// The driver lists the shape, and it multiplies correctly.
    Listed,
    /// The driver does not list it, yet it builds and multiplies correctly.
    Unlisted,
    /// It does not build or multiplies wrongly: why.
    Fails(String),
}

pub struct Bench {
    device: Arc<Device>,
    timer: Timer,
    empty: Pipeline,
    copy: Pipeline,
    read: Pipeline,
    fma: Pipeline,
    // variants built by `pipeline`, destroyed with the bench
    variants: std::sync::Mutex<Vec<Arc<Pipeline>>>,
    // measured once, on first use
    roofline: std::sync::OnceLock<Roofline>,
    // what the warm-up's FMA kernel binds (written only on a sum it never makes)
    spin_out: Arc<Buffer>,
    // NvPerf's sampler, opened on first use, or why there is none
    sampler: std::sync::OnceLock<
        std::result::Result<std::sync::Mutex<crate::counters::Sampler>, String>,
    >,
}

/// Where [`compile`] finds `glslc`: this variable, else `glslc` on the path.
pub const GLSLC_ENV: &str = "GLSLC";

/// The Vulkan version a GLSL kernel compiles for: 1.2 (SPIR-V 1.5) by default, 1.3 (SPIR-V 1.6) for the extensions
/// only it carries (NV_cooperative_matrix2 among them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Target {
    #[default]
    Vulkan12,
    Vulkan13,
}

impl Target {
    fn glslc_arg(self) -> &'static str {
        match self {
            Self::Vulkan12 => "--target-env=vulkan1.2",
            Self::Vulkan13 => "--target-env=vulkan1.3",
        }
    }
}

/// Where [`compile`] finds `slangc` for a `.slang` source: this variable, else `slangc` on the path.
pub const SLANGC_ENV: &str = "SLANGC";
// SPIR-V 1.5, as Vulkan 1.2 takes it
const SLANG_PROFILE: &str = "spirv_1_5";

/// `source` compiled to SPIR-V now, by `slangc` for a `.slang` file and `glslc` otherwise, with `defines`
/// (`NAME=VALUE`, or `NAME` where the value is empty) and the source's directory on the include path: a kernel variant
/// for [`Bench::pipeline`] without rebuilding.
pub fn compile(source: &std::path::Path, defines: &[(&str, &str)]) -> Result<Vec<u8>> {
    compile_for(source, defines, Target::default())
}

/// [`compile`] for `target` (a `.slang` source keeps its own profile).
pub fn compile_for(
    source: &std::path::Path,
    defines: &[(&str, &str)],
    target: Target,
) -> Result<Vec<u8>> {
    compile_with(source, source.parent(), defines, target)
}

// `source` compiled with `include` on the include path (a variant written elsewhere includes its original's neighbors)
pub(crate) fn compile_with(
    source: &std::path::Path,
    include: Option<&std::path::Path>,
    defines: &[(&str, &str)],
    target: Target,
) -> Result<Vec<u8>> {
    let slang = source.extension().is_some_and(|ext| ext == "slang");
    let (env, default) = if slang {
        (SLANGC_ENV, "slangc")
    } else {
        (GLSLC_ENV, "glslc")
    };
    let compiler = std::env::var(env).unwrap_or_else(|_| default.into());
    let mut command = std::process::Command::new(&compiler);
    // slangc writes no SPIR-V to stdout, so a file it is
    let spv = std::env::temp_dir().join(format!(
        "vulkan-kit-{}-{}.spv",
        std::process::id(),
        NEXT_COMPILE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    if slang {
        command.args([
            "-target",
            "spirv",
            "-profile",
            SLANG_PROFILE,
            "-entry",
            "main",
            "-stage",
            "compute",
            "-O3",
        ]);
    } else {
        command.args([target.glslc_arg(), "-O", "-Werror"]);
    }
    if let Some(dir) = include {
        command.arg("-I").arg(dir);
    }
    command.arg("-I").arg(KIT_INCLUDE);
    for (name, value) in defines {
        command.arg(if value.is_empty() {
            format!("-D{name}")
        } else {
            format!("-D{name}={value}")
        });
    }
    let out = command
        .arg(source)
        .arg("-o")
        .arg(&spv)
        .output()
        .map_err(|err| Error::Invalid(format!("{compiler}: {err}")))?;
    let read = std::fs::read(&spv);
    let _ = std::fs::remove_file(&spv);
    if !out.status.success() {
        return Err(Error::Invalid(format!(
            "{compiler} on {} with {defines:?}: {}",
            source.display(),
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    read.map_err(|err| Error::Invalid(format!("{compiler} wrote no SPIR-V: {err}")))
}

static NEXT_COMPILE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Bench {
    pub fn new(device: &Arc<Device>) -> Result<Self> {
        let cache = PipelineCache::open(device)?;
        let built = cache.build_all(
            device,
            &[
                PipelineSpec::new(shaders::EMPTY, 1, 0, "bench_empty"),
                PipelineSpec::new(shaders::COPY, 2, 4, "bench_copy"),
                PipelineSpec::new(shaders::READ, 2, 8, "bench_read"),
                PipelineSpec::new(shaders::FMA, 1, 8, "bench_fma"),
            ],
        );
        cache.finish(device);
        let [empty, copy, read, fma]: [Pipeline; 4] = built?
            .try_into()
            .unwrap_or_else(|_| unreachable!("a pipeline a spec"));
        Ok(Self {
            device: device.clone(),
            timer: Timer::new(device, 2)?,
            empty,
            copy,
            read,
            fma,
            variants: std::sync::Mutex::default(),
            roofline: std::sync::OnceLock::new(),
            spin_out: Arc::new(Buffer::new(
                device,
                FMA_GROUPS as usize * WORKGROUP as usize * 4,
            )?),
            sampler: std::sync::OnceLock::new(),
        })
    }

    /// A pipeline from `spirv` (as [`compile`] gives it) over `bindings` storage buffers and `push_bytes` of push
    /// constants, destroyed with the bench. Its SPIR-V and name live as long as the process: variants are few.
    pub fn pipeline(
        &self,
        spirv: Vec<u8>,
        bindings: usize,
        push_bytes: u32,
        name: impl Into<String>,
    ) -> Result<Arc<Pipeline>> {
        self.specialized_pipeline(spirv, bindings, push_bytes, name, None, &[])
    }

    /// As [`Self::pipeline`], built as the shipped spec builds it: a required `subgroup` size and specialization
    /// constants 0, 1, ... set to `constants` (none: the shader's defaults).
    pub fn specialized_pipeline(
        &self,
        spirv: Vec<u8>,
        bindings: usize,
        push_bytes: u32,
        name: impl Into<String>,
        subgroup: Option<u32>,
        constants: &[u32],
    ) -> Result<Arc<Pipeline>> {
        let spirv: &'static [u8] = Box::leak(spirv.into_boxed_slice());
        let name: &'static str = Box::leak(name.into().into_boxed_str());
        let constants: &'static [u32] = Box::leak(constants.to_vec().into_boxed_slice());
        self.build(
            PipelineSpec::new(spirv, bindings, push_bytes, name)
                .subgroup(subgroup)
                .constants(constants),
        )
    }

    // `spec`'s pipeline, destroyed with the bench
    /// Every dispatch recorded under `root` ([`crate::RECORD_ENV`]) run alone: its snapshot buffers as recorded, the
    /// rest zeroed, timed over its whole grid and cut to one workgroup (see [`Replayed`]); with the records whose
    /// buffers would not allocate here (a binding past the device's limit), and why.
    pub fn replay_recorded(
        &self,
        root: &std::path::Path,
        warmup: usize,
        reps: usize,
    ) -> Result<(Vec<Replayed>, Vec<Skipped>)> {
        self.replay(root, warmup, reps, false)
    }

    /// [`Self::replay_recorded`], each dispatch with large bindings also timed filled nonzero, alternated with zeroed
    /// ([`Replayed::fill_sensitive`]); nonzero is garbage as an index, so a dispatch indexing through a large binding
    /// may fault.
    pub fn replay_recorded_checking_fill(
        &self,
        root: &std::path::Path,
        warmup: usize,
        reps: usize,
    ) -> Result<(Vec<Replayed>, Vec<Skipped>)> {
        self.replay(root, warmup, reps, true)
    }

    fn replay(
        &self,
        root: &std::path::Path,
        warmup: usize,
        reps: usize,
        check_fill: bool,
    ) -> Result<(Vec<Replayed>, Vec<Skipped>)> {
        let mut out = Vec::new();
        let mut skipped = Vec::new();
        for recorded in crate::record::Recorded::read_all(root)? {
            let made: Result<Vec<Arc<Buffer>>> = recorded
                .buffers
                .iter()
                .map(|(size, snapshot)| {
                    Ok(Arc::new(match snapshot {
                        Some(bytes) => Buffer::with_bytes(&self.device, bytes)?,
                        None => Buffer::new(&self.device, *size as usize)?,
                    }))
                })
                .collect();
            let buffers = match made {
                Ok(buffers) => buffers,
                Err(err) => {
                    skipped.push((recorded.dir.display().to_string(), err.to_string()));
                    continue;
                }
            };
            let pipeline = self.build(recorded.spec())?;
            self.device.submit(|r| {
                for (buffer, (size, snapshot)) in buffers.iter().zip(&recorded.buffers) {
                    if snapshot.is_none() {
                        r.fill(buffer.buffer, *size, 0);
                    }
                    r.retain(buffer.clone());
                }
                Ok(())
            })?;
            let handles: Vec<_> = buffers.iter().map(|b| b.buffer).collect();
            let mut rep = |r: &Recorder<'_>, _: usize| {
                pipeline.dispatch(r, &handles, &recorded.push, recorded.groups);
                for buffer in &buffers {
                    r.retain(buffer.clone());
                }
                Ok(())
            };
            let ns = self.time(warmup, reps, &mut rep)?;
            let groups = recorded
                .groups
                .iter()
                .map(|&g| u64::from(g))
                .product::<u64>();
            let one_ns = if groups > 1 {
                Some(
                    crate::pipeline::with_grid_cap(Some(1), || self.time(warmup, reps, &mut rep))
                        .0?,
                )
            } else {
                None
            };
            let large: Vec<(vk::Buffer, u64)> = buffers
                .iter()
                .zip(&recorded.buffers)
                .filter(|(_, (_, snapshot))| snapshot.is_none())
                .map(|(buffer, (size, _))| (buffer.buffer, *size))
                .collect();
            let nonzero = if check_fill && !large.is_empty() {
                let mut zeroed = Vec::with_capacity(FILL_ROUNDS);
                let mut filled = Vec::with_capacity(FILL_ROUNDS);
                for _ in 0..FILL_ROUNDS {
                    for (word, times) in [(0, &mut zeroed), (NONZERO_FILL, &mut filled)] {
                        self.device.submit(|r| {
                            for &(buffer, size) in &large {
                                r.fill(buffer, size, word);
                            }
                            Ok(())
                        })?;
                        times.push(self.time(warmup, reps, &mut rep)?);
                    }
                }
                let median = |times: &mut Vec<f64>| {
                    times.sort_by(f64::total_cmp);
                    times[times.len() / 2]
                };
                let spread = |times: &[f64]| {
                    times.iter().copied().fold(0.0, f64::max)
                        / times.iter().copied().fold(f64::INFINITY, f64::min)
                        - 1.0
                };
                let spread = spread(&zeroed).max(spread(&filled));
                Some((median(&mut filled) / median(&mut zeroed), spread))
            } else {
                None
            };
            let host = buffers.iter().any(|b| b.in_host_memory());
            out.push(Replayed {
                recorded,
                groups,
                ns,
                one_ns,
                host,
                nonzero,
            });
            // the pool would keep each dispatch's buffers, and later ones would land in host memory
            drop(buffers);
            self.device.synchronize()?;
            self.device.release_idle();
        }
        Ok((out, skipped))
    }

    /// `recorded` against `candidates` over its own buffers: each candidate's GPU time, and how far the bindings the
    /// recorded pipeline writes end from where it leaves them, both run once on freshly restored buffers. `fill` is
    /// what the bindings past the snapshot limit hold.
    pub fn replay_against(
        &self,
        recorded: &crate::record::Recorded,
        candidates: &mut [Candidate<'_>],
        fill: Fill,
        warmup: usize,
        reps: usize,
    ) -> Result<Vec<Against>> {
        let pipeline = self.build(recorded.spec())?;
        let writes = pipeline.writes();
        let restored = || -> Result<Vec<Arc<Buffer>>> {
            recorded
                .buffers
                .iter()
                .map(|(size, snapshot)| {
                    let bytes = match snapshot {
                        Some(bytes) => bytes.clone(),
                        None => fill.bytes(*size as usize),
                    };
                    Ok(Arc::new(Buffer::with_bytes(&self.device, &bytes)?))
                })
                .collect()
        };
        let written = |buffers: &[Arc<Buffer>]| -> Result<Vec<Vec<u8>>> {
            buffers
                .iter()
                .enumerate()
                .filter(|(b, _)| writes >> b & 1 == 1)
                .map(|(_, buffer)| buffer.read())
                .collect()
        };
        let mut reference = |r: &Recorder<'_>, replaying: &Replaying<'_>| {
            let handles: Vec<_> = replaying.buffers.iter().map(|b| b.buffer).collect();
            pipeline.dispatch(r, &handles, replaying.push, replaying.groups);
            Ok(())
        };
        let mut runs: Vec<(&str, &mut ReplayRun<'_>)> = vec![("recorded", &mut reference)];
        for candidate in candidates.iter_mut() {
            runs.push((&candidate.name, &mut *candidate.run));
        }
        let mut out = Vec::new();
        let mut want: Option<Vec<Vec<u8>>> = None;
        for (name, run) in runs {
            let buffers = restored()?;
            let replaying = Replaying {
                buffers: &buffers,
                push: &recorded.push,
                groups: recorded.groups,
            };
            self.device.submit(|r| {
                run(r, &replaying)?;
                for buffer in &buffers {
                    r.retain(buffer.clone());
                }
                Ok(())
            })?;
            let got = written(&buffers)?;
            let (words, differing, max_rel) = match &want {
                None => (0, 0, 0.0),
                Some(want) => compare(want, &got),
            };
            want.get_or_insert(got);
            let ns = self.time(warmup, reps, |r, _| {
                run(r, &replaying)?;
                for buffer in &buffers {
                    r.retain(buffer.clone());
                }
                Ok(())
            })?;
            out.push(Against {
                name: name.to_string(),
                ns,
                words,
                differing,
                max_rel,
            });
        }
        Ok(out)
    }

    fn build(&self, spec: PipelineSpec) -> Result<Arc<Pipeline>> {
        let cache = PipelineCache::open(&self.device)?;
        let built = cache.build_all(&self.device, &[spec]);
        cache.finish(&self.device);
        let pipeline = Arc::new(built?.pop().expect("a pipeline a spec"));
        self.variants
            .lock()
            .expect("variant list lock")
            .push(pipeline.clone());
        Ok(pipeline)
    }

    /// Whether one subgroup multiplies `m x k` by `k x n` matrices of `operands` correctly, and whether the driver lists
    /// that shape: a driver's compiler may take shapes it does not list (outside the spec, so worth checking again after
    /// a driver update). A shape the driver cannot build may also crash it; run unlisted shapes in a process of their
    /// own.
    pub fn check_matrix_shape(
        &self,
        operands: MatrixOperands,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<ShapeCheck> {
        let (operand, accumulator) = operands.elements();
        self.check_matrix(operand, accumulator, [m, n, k])
    }

    /// [`Self::check_matrix_shape`] for any operand and accumulator types, `shape` being m, n, k.
    pub fn check_matrix(
        &self,
        operand: Element,
        accumulator: Element,
        shape: [u32; 3],
    ) -> Result<ShapeCheck> {
        let features = self.device.features();
        if !features.cooperative_matrix {
            return Ok(ShapeCheck::Fails("no cooperative matrices".into()));
        }
        let enabled = match operand {
            Element::I8 | Element::U8 => features.shader_int8,
            Element::Bf16 => features.bfloat16_matrix,
            Element::E4m3 | Element::E5m2 => features.float8_matrix,
            _ => true,
        };
        if !enabled {
            return Ok(ShapeCheck::Fails(format!("no {operand} shader arithmetic")));
        }
        let [m, n, k] = shape;
        let listed = self.device.cooperative_matrix_shapes().iter().any(|p| {
            (p.m, p.n, p.k) == (m, n, k)
                && Element::from_component(p.a) == Some(operand)
                && Element::from_component(p.b) == Some(operand)
                && Element::from_component(p.c) == Some(accumulator)
                && Element::from_component(p.result) == Some(accumulator)
                && p.scope == vk::ScopeKHR::SUBGROUP
        });
        let Some((check, ..)) = matrix_kernels(operand, accumulator) else {
            return Ok(ShapeCheck::Fails(format!(
                "not built: the build's glslc cannot compile {operand} matrices"
            )));
        };
        let name = format!("{operand}>{accumulator} {m}x{n}x{k}");
        let width = self.matrix_subgroup();
        let pipeline = match self.matrix_pipeline(check, [m, n, k, width], SHAPE_BINDINGS, 0, name)
        {
            Ok(pipeline) => pipeline,
            Err(err) => return Ok(ShapeCheck::Fails(format!("pipeline: {err}"))),
        };
        let (m, n, k) = (m as usize, n as usize, k as usize);
        // small integers, exact in every operand type and in their sums
        let signed = !matches!(operand, Element::U8);
        let value = |i: usize| -> i32 {
            if signed {
                (i * 7 + 3) as i32 % 9 - 4
            } else {
                (i * 7 + 3) as i32 % 5
            }
        };
        let a: Vec<i32> = (0..m * k).map(value).collect();
        let b: Vec<i32> = (0..k * n).map(|i| value(i * 5 + 1)).collect();
        let pack = |values: &[i32], element: Element| -> Vec<u8> {
            let width = element.bits() as usize / 8;
            values
                .iter()
                .flat_map(|&v| element.small_int_bits(v).to_le_bytes()[..width].to_vec())
                .collect()
        };
        let (a_buf, b_buf) = (
            Buffer::with_bytes(&self.device, &pack(&a, operand))?,
            Buffer::with_bytes(&self.device, &pack(&b, operand))?,
        );
        let out_width = accumulator.bits() as usize / 8;
        let c_buf = Buffer::new(&self.device, m * n * out_width)?;
        self.device.submit(|r| {
            pipeline.dispatch(
                r,
                &[a_buf.buffer, b_buf.buffer, c_buf.buffer],
                &[],
                [1, 1, 1],
            );
            Ok(())
        })?;
        let mut out = vec![0u8; m * n * out_width];
        c_buf.read_into(&mut out)?;
        let got: Vec<f64> = out
            .chunks_exact(out_width)
            .map(|bytes| {
                let mut word = [0u8; 4];
                word[..out_width].copy_from_slice(bytes);
                accumulator.decode(u32::from_le_bytes(word))
            })
            .collect();
        let want = |r: usize, c: usize| -> f64 {
            (0..k).map(|j| f64::from(a[r * k + j] * b[j * n + c])).sum()
        };
        // float units need not sum as IEEE does (RDNA3's WMMA leaves small sums a few f32 steps off), so a float
        // accumulator may round each of its k additions; an integer one stays exact
        let bound = |r: usize, c: usize| -> f64 {
            let magnitude: f64 = (0..k)
                .map(|j| f64::from((a[r * k + j] * b[j * n + c]).abs()))
                .sum();
            magnitude * k as f64 * accumulator.epsilon()
        };
        let wrong: Vec<(usize, usize)> = (0..m * n)
            .map(|i| (i / n, i % n))
            .filter(|&(r, c)| (got[r * n + c] - want(r, c)).abs() > bound(r, c))
            .collect();
        if let Some(&(r, c)) = wrong.first() {
            return Ok(ShapeCheck::Fails(format!(
                "wrong: {} of {} products, first ({r}, {c}): {} for {}",
                wrong.len(),
                m * n,
                got[r * n + c],
                want(r, c)
            )));
        }
        Ok(if listed {
            ShapeCheck::Listed
        } else {
            ShapeCheck::Unlisted
        })
    }

    /// Where each lane's elements of a cooperative-matrix fragment sit at `shape` (m, n, k) with `operand` inputs into
    /// `accumulator` sums: per fragment (A m x k, B k x n, the accumulator m x n), per lane, each element's (row, col).
    /// KHR fragments are opaque; a kernel that pins a layout (indexes its elements by row and column at compile time)
    /// reads it here, and checks it on the device with `kit_matrix_layout.glsl`.
    pub fn matrix_layout(
        &self,
        operand: Element,
        accumulator: Element,
        shape: [u32; 3],
    ) -> Result<MatrixLayout> {
        let Some((.., layout)) = matrix_kernels(operand, accumulator) else {
            return Err(crate::Error::Invalid(format!(
                "no {operand} into {accumulator} matrix kernels in this build"
            )));
        };
        let [m, n, k] = shape;
        let width = self.matrix_subgroup();
        let pipeline = self.matrix_pipeline(
            layout,
            [m, n, k, width],
            1,
            0,
            format!("layout {operand}>{accumulator} {m}x{n}x{k}"),
        )?;
        let words = MATRIX_FRAGMENTS + MATRIX_FRAGMENTS * width as usize * MATRIX_LAYOUT_MAX_ELEMS;
        let out = Buffer::new(&self.device, words * 4)?;
        self.device.submit(|r| {
            pipeline.dispatch(r, &[out.buffer], &[], [1, 1, 1]);
            Ok(())
        })?;
        let mut bytes = vec![0u8; words * 4];
        out.read_into(&mut bytes)?;
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect();
        let fragment = |index: usize, cols: u32| -> Result<Vec<Vec<(u32, u32)>>> {
            let len = words[index] as usize;
            if len > MATRIX_LAYOUT_MAX_ELEMS {
                return Err(crate::Error::Invalid(format!(
                    "{len} elements a lane, past the probe's {MATRIX_LAYOUT_MAX_ELEMS}"
                )));
            }
            let base = MATRIX_FRAGMENTS + index * width as usize * MATRIX_LAYOUT_MAX_ELEMS;
            Ok((0..width as usize)
                .map(|lane| {
                    let at = base + lane * MATRIX_LAYOUT_MAX_ELEMS;
                    words[at..at + len]
                        .iter()
                        .map(|&p| (p / cols, p % cols))
                        .collect()
                })
                .collect())
        };
        Ok(MatrixLayout {
            a: fragment(0, k)?,
            b: fragment(1, n)?,
            accumulator: fragment(2, n)?,
        })
    }

    fn matrix_subgroup(&self) -> u32 {
        self.device
            .features()
            .matrix_subgroup
            .unwrap_or_else(|| self.device.subgroup_size())
    }

    // a built-in matrix kernel's pipeline with its specialization constants (m, n, k, workgroup width), its subgroups
    // pinned to the matrix kernels' width where the device needs that
    fn matrix_pipeline(
        &self,
        spirv: &'static [u8],
        constants: [u32; 4],
        bindings: usize,
        push_bytes: u32,
        name: String,
    ) -> Result<Arc<Pipeline>> {
        let pin = self
            .device
            .features()
            .subgroup_pinned
            .then(|| self.matrix_subgroup());
        let name: &'static str = Box::leak(name.into_boxed_str());
        let constants: &'static [u32] = Box::leak(Box::new(constants));
        self.build(
            PipelineSpec::new(spirv, bindings, push_bytes, name)
                .subgroup(pin)
                .constants(constants),
        )
    }

    /// Runs work until the GPU's clocks leave their idle state (by `telemetry`, up to a few seconds), or for half a
    /// second where it cannot tell; true where the clocks were seen to rise.
    pub fn warm_up(&self, telemetry: &crate::Telemetry) -> Result<bool> {
        let start = std::time::Instant::now();
        loop {
            self.device.submit(|r| {
                for _ in 0..SPIN_DISPATCHES {
                    let push = [FMA_ITERATIONS, NEVER];
                    self.fma.dispatch(
                        r,
                        &[self.spin_out.buffer],
                        &push_bytes(&push),
                        [FMA_GROUPS, 1, 1],
                    );
                }
                r.retain(self.spin_out.clone());
                Ok(())
            })?;
            match telemetry.sample() {
                Some(state) if state.problem().is_none() => return Ok(true),
                Some(_) if start.elapsed() < WARM_UP_LIMIT => {}
                Some(_) => return Ok(false),
                None if start.elapsed() < WARM_UP_BLIND => {}
                None => return Ok(false),
            }
        }
    }

    /// The device it measures.
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// GPU nanoseconds per repetition of what `rep` records (called with the repetition's index, to rotate inputs
    /// past the caches), over `reps` repetitions after `warmup` more, all in one command buffer on this thread's
    /// stream. The dispatches' own hazards decide the barriers between repetitions, as in real work.
    pub fn time(
        &self,
        warmup: usize,
        reps: usize,
        mut rep: impl FnMut(&Recorder<'_>, usize) -> Result<()>,
    ) -> Result<f64> {
        Ok(self.sample(warmup, reps, &mut rep)?.ns)
    }

    /// [`Self::time`], with the barriers and commands a repetition records.
    pub fn sample(
        &self,
        warmup: usize,
        reps: usize,
        rep: &mut dyn FnMut(&Recorder<'_>, usize) -> Result<()>,
    ) -> Result<Sample> {
        let counts = self.device.record(|r| {
            r.track_units();
            r.reset_timer(&self.timer);
            for i in 0..warmup {
                rep(r, i)?;
            }
            // one more, untimed, after everything before it settled: its barriers are the ones within a repetition
            r.full_barrier();
            let settled = r.barriers();
            rep(r, warmup + reps)?;
            let within = r.barriers() - settled;
            r.mark(&self.timer, 0);
            let start = (r.barriers(), r.commands());
            for i in 0..reps {
                rep(r, warmup + i)?;
            }
            let end = (r.barriers(), r.commands());
            r.mark(&self.timer, 1);
            // the warmups dispatch what the reps do, so every pipeline noted is the reps'
            let pipelines = r.pipelines();
            Ok((
                end.0 - start.0,
                end.1 - start.1,
                (pipelines, r.units()),
                within,
            ))
        })?;
        self.device.synchronize()?;
        let per = reps.max(1) as f64;
        Ok(Sample {
            ns: self.timer.read()?[1] / per,
            barriers: counts.0 as f64 / per,
            barriers_within: counts.3 as f64,
            commands: counts.1 as f64 / per,
            pipelines: counts.2.0,
            units: counts.2.1,
        })
    }

    /// The hardware counters (NVIDIA, through NvPerf's runtime where [`crate::NVPERF_ENV`] or the kit's cache has it)
    /// while what `rep` records replays, as [`Self::sample`] runs it, repeated for a few milliseconds of GPU time per
    /// counter config; else why there are none. The device's samples: the GPU should run nothing else meanwhile.
    pub fn counters(
        &self,
        warmup: usize,
        reps: usize,
        rep: &mut dyn FnMut(&Recorder<'_>, usize) -> Result<()>,
    ) -> Result<std::result::Result<crate::Counters, String>> {
        let sampler = self.sampler.get_or_init(|| {
            crate::counters::Sampler::open(&self.device).map(std::sync::Mutex::new)
        });
        let sampler = match sampler {
            Ok(sampler) => sampler,
            Err(why) => return Ok(Err(why.clone())),
        };
        let mut sampler = sampler.lock().expect("sampler lock");
        sampler.measure(&mut || Ok(self.sample(warmup, reps, rep)?.ns * reps.max(1) as f64))
    }

    /// GPU nanoseconds a dispatch costs where it does nothing and each waits for the last on a barrier: what a
    /// dependent chain of dispatches pays beside its kernels' work.
    pub fn floor(&self, reps: usize) -> Result<f64> {
        let out = Arc::new(Buffer::new(&self.device, 4)?);
        let ns = self.time(FLOOR_WARMUP, reps, |r, _| {
            self.empty.dispatch(r, &[out.buffer], &[], [1, 1, 1]);
            Ok(())
        })?;
        Ok(ns)
    }

    /// The device's copy and read bandwidth and FMA rate, measured on buffers far past its caches.
    pub fn roofline(&self) -> Result<Roofline> {
        if let Some(roofline) = self.roofline.get() {
            return Ok(roofline.clone());
        }
        self.warm_up(&crate::Telemetry::new(&self.device))?;
        let measured = self.measure_roofline()?;
        Ok(self.roofline.get_or_init(|| measured).clone())
    }

    // a peak's time: the fastest of `PEAK_ROUNDS` timings, so a transient (a clock dip, another process's burst)
    // lowers no peak
    fn fastest(&self, mut rep: impl FnMut(&Recorder<'_>, usize) -> Result<()>) -> Result<f64> {
        let mut best = f64::INFINITY;
        for _ in 0..PEAK_ROUNDS {
            best = best.min(self.time(ROOFLINE_WARMUP, ROOFLINE_REPS, &mut rep)?);
        }
        Ok(best)
    }

    fn measure_roofline(&self) -> Result<Roofline> {
        let src = Arc::new(Buffer::new(&self.device, READ_BYTES)?);
        let dst = Arc::new(Buffer::new(&self.device, COPY_BYTES)?);
        let words = |bytes: usize| (bytes / 16) as u32;
        let copy_ns = self.fastest(|r, _| {
            let count = words(COPY_BYTES);
            self.copy.dispatch(
                r,
                &[src.buffer, dst.buffer],
                &count.to_ne_bytes(),
                [STREAM_GROUPS, 1, 1],
            );
            Ok(())
        })?;
        let read_ns = self.fastest(|r, _| {
            let push = [words(READ_BYTES), NEVER];
            self.read.dispatch(
                r,
                &[src.buffer, dst.buffer],
                &push_bytes(&push),
                [STREAM_GROUPS, 1, 1],
            );
            Ok(())
        })?;
        let fma_ns = self.fastest(|r, _| {
            let push = [FMA_ITERATIONS, f32::from_bits(NEVER).to_bits()];
            self.fma
                .dispatch(r, &[dst.buffer], &push_bytes(&push), [FMA_GROUPS, 1, 1]);
            Ok(())
        })?;
        let threads = f64::from(FMA_GROUPS * WORKGROUP);
        let per_thread = |ns: f64, ops: f64| threads * f64::from(FMA_ITERATIONS) * ops / ns / 1e3;
        let scalar = |spirv: &[u8], name: &str| -> Result<Option<f64>> {
            let Ok(pipeline) = self.pipeline(spirv.to_vec(), 1, 8, name) else {
                return Ok(None);
            };
            let ns = self.fastest(|r, _| {
                let push = [FMA_ITERATIONS, NEVER];
                pipeline.dispatch(r, &[dst.buffer], &push_bytes(&push), [FMA_GROUPS, 1, 1]);
                Ok(())
            })?;
            Ok(Some(ns))
        };
        let f16_fma_tflops = if self.device.features().shader_float16 {
            scalar(shaders::FMA_F16, "bench_fma_f16")?
                .map(|ns| per_thread(ns, FMA_FLOPS_PER_ITERATION))
        } else {
            None
        };
        let dot_tops =
            scalar(shaders::DOT, "bench_dot")?.map(|ns| per_thread(ns, DOT_OPS_PER_ITERATION));
        drop((src, dst));
        Ok(Roofline {
            copy_gbps: 2.0 * COPY_BYTES as f64 / copy_ns,
            read_gbps: READ_BYTES as f64 / read_ns,
            fma_tflops: per_thread(fma_ns, FMA_FLOPS_PER_ITERATION),
            f16_fma_tflops,
            dot_tops,
            matrix: self.measure_matrix_units()?,
            host: self.measure_host()?,
            compute_units: self.device.compute_units(),
            residency: self.measure_residency()?,
            unit_threads: self.device.unit_threads(),
            unit_registers: (self.device.properties().vendor_id == NVIDIA_VENDOR_ID)
                .then_some(NVIDIA_SM_REGISTERS),
        })
    }

    // each operand and accumulator pair the driver lists at subgroup scope, on its largest shape, checked then timed
    fn measure_matrix_units(&self) -> Result<Vec<MatrixPeak>> {
        if !self.device.features().cooperative_matrix {
            return Ok(Vec::new());
        }
        let mut largest: std::collections::BTreeMap<(Element, Element), [u32; 3]> =
            std::collections::BTreeMap::new();
        for p in self.device.cooperative_matrix_shapes() {
            let (Some(a), Some(b), Some(c), Some(result)) = (
                Element::from_component(p.a),
                Element::from_component(p.b),
                Element::from_component(p.c),
                Element::from_component(p.result),
            ) else {
                continue;
            };
            if a != b || c != result || p.scope != vk::ScopeKHR::SUBGROUP {
                continue;
            }
            let shape = largest.entry((a, c)).or_insert([p.m, p.n, p.k]);
            if p.m * p.n * p.k > shape.iter().product() {
                *shape = [p.m, p.n, p.k];
            }
        }
        let mut peaks = Vec::with_capacity(largest.len());
        for ((operand, accumulator), shape) in largest {
            let rate = match self.check_matrix(operand, accumulator, shape)? {
                ShapeCheck::Fails(why) => Err(why),
                _ => self.time_matrix_unit(operand, accumulator, shape)?,
            };
            peaks.push(MatrixPeak {
                unit: Unit::Matrix {
                    operand,
                    accumulator,
                },
                shape,
                rate,
            });
        }
        Ok(peaks)
    }

    // a matrix unit's rate, or why its peak kernel did not build
    fn time_matrix_unit(
        &self,
        operand: Element,
        accumulator: Element,
        shape: [u32; 3],
    ) -> Result<std::result::Result<f64, String>> {
        let Some((_, peak, _)) = matrix_kernels(operand, accumulator) else {
            return Ok(Err(format!(
                "not built: the build's glslc cannot compile {operand} matrices"
            )));
        };
        let [m, n, k] = shape;
        let width = MATRIX_SUBGROUPS * self.matrix_subgroup();
        let built = self.matrix_pipeline(
            peak,
            [m, n, k, width],
            1,
            12,
            format!("bench_matrix {operand}>{accumulator}"),
        );
        let pipeline = match built {
            Ok(pipeline) => pipeline,
            Err(err) => return Ok(Err(format!("peak kernel: {err}"))),
        };
        let invocations = MATRIX_GROUPS * MATRIX_SUBGROUPS * self.matrix_subgroup();
        let out = Buffer::new(&self.device, invocations as usize * 4)?;
        let value = if operand.is_integer() {
            1.0
        } else {
            MATRIX_FLOAT_VALUE
        };
        let push = push_bytes(&[MATRIX_ITERATIONS, NEVER, value.to_bits()]);
        let ns = self.fastest(|r, _| {
            pipeline.dispatch(r, &[out.buffer], &push, [MATRIX_GROUPS, 1, 1]);
            Ok(())
        })?;
        let macs = f64::from(MATRIX_GROUPS * MATRIX_SUBGROUPS * MATRIX_CHAINS)
            * f64::from(MATRIX_ITERATIONS)
            * shape.iter().map(|&v| f64::from(v)).product::<f64>();
        Ok(Ok(2.0 * macs / ns / 1e3))
    }

    fn measure_residency(&self) -> Result<Vec<(u32, u32)>> {
        crate::resident::measure_residency(&self.device)
    }

    // the bus both ways, a shader reading host memory, and a host thread's copies
    fn measure_host(&self) -> Result<HostPeaks> {
        let host = Buffer::host(&self.device, TRANSFER_BYTES)?;
        let local = Buffer::new(&self.device, TRANSFER_BYTES)?;
        let bytes = TRANSFER_BYTES as u64;
        let upload_ns = self.fastest(|r, _| {
            r.copy(host.buffer, 0, local.buffer, 0, bytes);
            Ok(())
        })?;
        // read while the transfers keep the link out of its idle speed
        let link = self.device.pci_address().and_then(Link::read);
        let download_ns = self.fastest(|r, _| {
            r.copy(local.buffer, 0, host.buffer, 0, bytes);
            Ok(())
        })?;
        let shader_read_ns = self.fastest(|r, _| {
            let push = [(TRANSFER_BYTES / 16) as u32, NEVER];
            self.read.dispatch(
                r,
                &[host.buffer, local.buffer],
                &push_bytes(&push),
                [STREAM_GROUPS, 1, 1],
            );
            Ok(())
        })?;
        drop((host, local));
        let src = vec![1u8; HOST_COPY_BYTES];
        let mut dst = vec![0u8; HOST_COPY_BYTES];
        let mut best = f64::INFINITY;
        for _ in 0..HOST_COPY_RUNS {
            let start = std::time::Instant::now();
            dst.copy_from_slice(std::hint::black_box(&src));
            std::hint::black_box(&dst);
            best = best.min(start.elapsed().as_nanos() as f64);
        }
        Ok(HostPeaks {
            upload_gbps: TRANSFER_BYTES as f64 / upload_ns,
            download_gbps: TRANSFER_BYTES as f64 / download_ns,
            shader_read_gbps: TRANSFER_BYTES as f64 / shader_read_ns,
            memcpy_gbps: HOST_COPY_BYTES as f64 / best,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
            link,
        })
    }
}

// the built-in check and peak kernels for `operand` into `accumulator`, where the build compiled them
// a pair's check, peak and layout kernels
fn matrix_kernels(
    operand: Element,
    accumulator: Element,
) -> Option<(&'static [u8], &'static [u8], &'static [u8])> {
    let (operand, accumulator) = (operand.to_string(), accumulator.to_string());
    shaders::MATRIX
        .iter()
        .find(|(o, a, ..)| *o == operand && *a == accumulator)
        .map(|&(_, _, check, peak, layout)| (check, peak, layout))
}

fn push_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_ne_bytes()).collect()
}

impl Drop for Bench {
    fn drop(&mut self) {
        if self.device.is_shut() {
            return;
        }
        // the pipelines' last dispatches finish first
        let _ = self.device.synchronize_all();
        // SAFETY: the device is idle, and nothing dispatches these again
        unsafe {
            for pipeline in [&self.empty, &self.copy, &self.read, &self.fma] {
                pipeline.destroy(self.device.raw());
            }
            for pipeline in self.variants.get_mut().expect("variant list lock").iter() {
                pipeline.destroy(self.device.raw());
            }
        }
    }
}

#[cfg(test)]
mod spirv_tests {
    // a plain local size, and one a specialization constant sets (the matrix kernels' width, constant 3)
    #[test]
    fn a_kernel_names_its_workgroup_size() {
        let words = |spirv: &[u8]| {
            ash::util::read_spv(&mut std::io::Cursor::new(spirv)).expect("built SPIR-V")
        };
        let residency = words(crate::resident::shaders::RESIDENCY);
        assert_eq!(
            crate::units::workgroup_threads(&residency, &[1024]),
            Some(32)
        );
        let (_, _, _, peak, _) = super::shaders::MATRIX[0];
        let peak = words(peak);
        assert_eq!(
            crate::units::workgroup_threads(&peak, &[16, 8, 16, 128]),
            Some(128)
        );
    }
}

#[cfg(all(test, feature = "device-tests"))]
mod tests {
    use super::*;
    use crate::{Compare, Executable, Variant};

    // an extension only Vulkan 1.3's SPIR-V carries compiles for that target and fails the default
    #[test]
    fn a_kernel_compiles_for_the_target_its_extensions_need() {
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("shaders/tests/needs_vulkan13.comp");
        assert!(compile(&source, &[]).is_err());
        let spirv = compile_for(&source, &[], Target::Vulkan13).expect("compiles for Vulkan 1.3");
        assert_eq!(spirv[..4], [0x03, 0x02, 0x23, 0x07]);
    }

    // NvPerf's sampler reads the warm-up's FMA kernel as issue bound with DRAM idle, and `selected` (one warp an issue
    // by definition, counted in another pass than the issues) near 1: the stalls' per-nanosecond scaling holds
    // (skips where there is no runtime)
    #[test]
    fn counters_read_an_fma_kernel_as_issue_bound() -> Result<()> {
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let bench = Bench::new(&device)?;
        let counters = bench.counters(1, 20, &mut |r, _| {
            let push = [FMA_ITERATIONS, NEVER];
            bench.fma.dispatch(
                r,
                &[bench.spin_out.buffer],
                &push_bytes(&push),
                [FMA_GROUPS, 1, 1],
            );
            r.retain(bench.spin_out.clone());
            Ok(())
        })?;
        let counters = match counters {
            Ok(counters) => counters,
            Err(why) => {
                eprintln!("skipping: {why}");
                return Ok(());
            }
        };
        eprintln!("{counters}");
        let share = |name| counters.shares.iter().find(|s| s.0 == name).map(|s| s.1);
        assert!(counters.samples > 10, "{counters:?}");
        assert!(share("issue").is_some_and(|v| v > 50.0), "{counters:?}");
        assert!(share("DRAM").is_some_and(|v| v < 20.0), "{counters:?}");
        let selected = counters
            .stalls
            .iter()
            .find(|s| s.0 == "selected")
            .map(|s| s.1);
        assert!(
            selected.is_some_and(|v| (0.9..1.1).contains(&v)),
            "{counters:?}"
        );
        Ok(())
    }

    // the matrix shapes a kernel may be written for differ by vendor and driver; prints them for the device at hand
    #[test]
    fn cooperative_matrix_shapes_are_listed() -> Result<()> {
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let shapes = device.cooperative_matrix_shapes();
        eprintln!(
            "{}: {} cooperative-matrix shapes",
            device.device_name(),
            shapes.len()
        );
        for p in &shapes {
            eprintln!(
                "  {}x{}x{} {:?} x {:?} + {:?} -> {:?} {:?}",
                p.m, p.n, p.k, p.a, p.b, p.c, p.result, p.scope
            );
        }
        if device.features().cooperative_matrix {
            assert!(!shapes.is_empty());
        }
        Ok(())
    }

    // covers, or a covering fragment repeated over the wave's two halves, as RDNA3's WMMA holds its operands
    fn holds_each_place(fragment: &[Vec<(u32, u32)>], rows: u32, cols: u32) -> bool {
        let (low, high) = fragment.split_at(fragment.len() / 2);
        MatrixLayout::covers(fragment, rows, cols)
            || (low == high && MatrixLayout::covers(low, rows, cols))
    }

    // every shape the driver lists multiplies correctly through the check (its ground truth), then candidates it does
    // not list are tried: Ampere's int8 MMA takes k = 16, which NVIDIA's Vulkan driver lists only at k = 32
    // every listed subgroup shape's fragments hold each place once (once a half-wave on RDNA3); NVIDIA's 16 x 16 int32
    // accumulator and int8 operands are the layouts kit_matrix_layout.glsl pins (kit_nv_acc16_*, kit_nv_i8_a16_*,
    // kit_nv_i8_b16_*)
    #[test]
    fn matrix_layouts_cover_their_fragments() -> Result<()> {
        const NVIDIA: u32 = 0x10de;
        let options = crate::Options {
            cooperative_matrix: Some(32),
            ..Default::default()
        };
        let device = match Device::open(0, &options) {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        if !device.features().cooperative_matrix {
            eprintln!("skipping: no cooperative matrices");
            return Ok(());
        }
        let bench = Bench::new(&device)?;
        let mut read = 0;
        for p in device.cooperative_matrix_shapes() {
            let (Some(operand), Some(accumulator)) =
                (Element::from_component(p.a), Element::from_component(p.c))
            else {
                continue;
            };
            if p.scope != vk::ScopeKHR::SUBGROUP
                || p.b != p.a
                || p.result != p.c
                || matrix_kernels(operand, accumulator).is_none()
                || matches!(
                    bench.check_matrix(operand, accumulator, [p.m, p.n, p.k])?,
                    ShapeCheck::Fails(_)
                )
            {
                continue;
            }
            let layout = bench.matrix_layout(operand, accumulator, [p.m, p.n, p.k])?;
            let name = format!("{operand}>{accumulator} {}x{}x{}", p.m, p.n, p.k);
            assert!(
                holds_each_place(&layout.a, p.m, p.k),
                "{name} A: {:?}",
                layout.a
            );
            assert!(
                holds_each_place(&layout.b, p.k, p.n),
                "{name} B: {:?}",
                layout.b
            );
            assert!(
                holds_each_place(&layout.accumulator, p.m, p.n),
                "{name} accumulator: {:?}",
                layout.accumulator
            );
            eprintln!(
                "{name}: lane 0 A {:?}, B {:?}, accumulator {:?}",
                layout.a[0], layout.b[0], layout.accumulator[0]
            );
            if device.properties().vendor_id == NVIDIA
                && (operand, accumulator, p.m, p.n) == (Element::I8, Element::I32, 16, 8)
            {
                for (lane, elements) in layout.accumulator.iter().enumerate() {
                    let lane = lane as u32;
                    let pinned: Vec<(u32, u32)> = (0..4)
                        .map(|e| (lane / 4 + ((e >> 1) & 1) * 8, (lane % 4) * 2 + (e & 1)))
                        .collect();
                    assert_eq!(elements, &pinned, "{name} lane {lane}");
                }
            }
            if device.properties().vendor_id == NVIDIA
                && (operand, accumulator, p.m, p.n) == (Element::I8, Element::I32, 16, 16)
            {
                for (lane, elements) in layout.accumulator.iter().enumerate() {
                    let lane = lane as u32;
                    let pinned: Vec<(u32, u32)> = (0..8)
                        .map(|e| {
                            (
                                lane / 4 + ((e >> 2) & 1) * 8,
                                (lane % 4) * 2 + (e & 1) + ((e >> 1) & 1) * 8,
                            )
                        })
                        .collect();
                    assert_eq!(elements, &pinned, "{name} lane {lane}");
                }
                // kit_nv_i8_a16_row/col, and B as their transpose
                let k = p.k;
                for (lane, (a, b)) in layout.a.iter().zip(&layout.b).enumerate() {
                    let lane = lane as u32;
                    let pinned: Vec<(u32, u32)> = (0..k / 2)
                        .map(|e| {
                            (
                                lane / 4 + e / (k / 4) * 8,
                                (lane % 4) * 4 + (e & 3) + (e >> 2) % (k / 16) * 16,
                            )
                        })
                        .collect();
                    let transposed: Vec<(u32, u32)> = pinned.iter().map(|&(r, c)| (c, r)).collect();
                    assert_eq!(a, &pinned, "{name} A lane {lane}");
                    assert_eq!(b, &transposed, "{name} B lane {lane}");
                }
            }
            read += 1;
        }
        eprintln!("{read} layouts read");
        Ok(())
    }

    #[test]
    fn listed_matrix_shapes_check_out_and_unlisted_ones_are_tried() -> Result<()> {
        const UNLISTED: [(MatrixOperands, u32, u32, u32); 3] = [
            (MatrixOperands::Int8, 16, 8, 16),
            (MatrixOperands::Int8, 16, 16, 16),
            (MatrixOperands::F16, 16, 8, 32),
        ];
        let options = crate::Options {
            cooperative_matrix: Some(32),
            cooperative_matrix2: true,
            ..Default::default()
        };
        let device = match Device::open(0, &options) {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        if !device.features().cooperative_matrix {
            eprintln!("skipping: no cooperative matrices");
            return Ok(());
        }
        let bench = Bench::new(&device)?;
        let mut tried = vec![];
        for p in device.cooperative_matrix_shapes() {
            let operands = match (p.a, p.b, p.c, p.result, p.scope) {
                (
                    vk::ComponentTypeKHR::SINT8,
                    vk::ComponentTypeKHR::SINT8,
                    c,
                    r,
                    vk::ScopeKHR::SUBGROUP,
                ) if c == vk::ComponentTypeKHR::SINT32
                    && r == c
                    && device.features().shader_int8 =>
                {
                    MatrixOperands::Int8
                }
                (
                    vk::ComponentTypeKHR::FLOAT16,
                    vk::ComponentTypeKHR::FLOAT16,
                    c,
                    r,
                    vk::ScopeKHR::SUBGROUP,
                ) if c == vk::ComponentTypeKHR::FLOAT32 && r == c => MatrixOperands::F16,
                _ => continue,
            };
            let check = bench.check_matrix_shape(operands, p.m, p.n, p.k)?;
            assert_eq!(
                check,
                ShapeCheck::Listed,
                "{operands:?} {}x{}x{}",
                p.m,
                p.n,
                p.k
            );
            tried.push((operands, p.m, p.n, p.k));
        }
        eprintln!(
            "{}: {} listed shapes check out",
            device.device_name(),
            tried.len()
        );
        for (operands, m, n, k) in UNLISTED.into_iter().filter(|s| !tried.contains(s)) {
            let check = bench.check_matrix_shape(operands, m, n, k)?;
            eprintln!("  {operands:?} {m}x{n}x{k}: {check:?}");
        }
        for f in device.cooperative_matrix_flexible_shapes() {
            eprintln!(
                "  flexible {}x{}x{} granules {:?} x {:?} + {:?} -> {:?} {:?} ({} invocations{})",
                f.m_granularity,
                f.n_granularity,
                f.k_granularity,
                f.a,
                f.b,
                f.c,
                f.result,
                f.scope,
                f.workgroup_invocations,
                if f.saturating { ", saturating" } else { "" }
            );
        }
        Ok(())
    }

    // under PROFILE_ENV the host's reads and writes of device memory are counted, and a copy is a row of its own rather
    // than time charged to the next dispatch
    #[test]
    fn a_profile_counts_host_transfers_and_times_copies_apart() -> Result<()> {
        const BYTES: usize = 1 << 20;
        // SAFETY: nextest runs each test in a process of its own, and nothing else reads the environment here
        unsafe { std::env::set_var(crate::PROFILE_ENV, "1") };
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let mut buffer = Buffer::new(&device, BYTES)?;
        buffer.write(0, &vec![7u8; BYTES])?;
        let back = buffer.read()?;
        assert!(back.iter().all(|&b| b == 7));
        let [(read, reads, largest_read), (uploaded, uploads, _)] = crate::stream::take_transfers();
        assert!(
            read >= BYTES as u64 && largest_read >= BYTES as u64,
            "{read} bytes in {reads}"
        );
        assert!(
            uploaded >= BYTES as u64 && uploads >= 1,
            "{uploaded} bytes in {uploads}"
        );
        if !buffer.is_mapped() {
            let rows = device.take_profile()?;
            assert!(
                rows.iter()
                    .any(|&(name, count, _)| name == "copy" && count >= 2),
                "{rows:?}"
            );
        }
        Ok(())
    }

    // replays submitted back to back overlap, each resetting the capture's timestamp pools as it starts: every one is
    // still timed, from its own copy of them
    #[test]
    fn a_profile_times_every_overlapping_replay() -> Result<()> {
        const DISPATCHES: usize = 3;
        const REPLAYS: usize = 32;
        // SAFETY: nextest runs each test in a process of its own, and nothing else reads the environment here
        unsafe { std::env::set_var(crate::PROFILE_ENV, "1") };
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let bench = Bench::new(&device)?;
        // a read long enough (a few ms) that the next replay is submitted while one runs
        let src = Arc::new(Buffer::new(&device, READ_BYTES)?);
        let sink = Arc::new(Buffer::new(&device, COPY_BYTES)?);
        device.begin_capture()?;
        device.record(|r| {
            for _ in 0..DISPATCHES {
                bench.read.dispatch(
                    r,
                    &[src.buffer, sink.buffer],
                    &push_bytes(&[(READ_BYTES / 16) as u32, NEVER]),
                    [STREAM_GROUPS, 1, 1],
                );
            }
            r.retain(src.clone());
            r.retain(sink.clone());
            Ok(())
        })?;
        let capture = device.end_capture()?;
        device.take_profile()?;
        for _ in 0..REPLAYS {
            device.replay(&capture)?;
        }
        let rows = device.take_profile()?;
        let timed: u64 = rows
            .iter()
            .filter(|&&(name, _, _)| name != "copy")
            .map(|&(_, count, _)| count)
            .sum();
        assert_eq!(timed, (DISPATCHES * REPLAYS) as u64, "{rows:?}");
        Ok(())
    }

    // under STATISTICS_ENV a timing names the pipelines it dispatched, with the driver's statistics where it gives them
    #[test]
    fn statistics_follow_the_pipelines_a_timing_dispatched() -> Result<()> {
        // SAFETY: nextest runs each test in a process of its own, and nothing else reads the environment here
        unsafe { std::env::set_var(crate::STATISTICS_ENV, "1") };
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        if !device.features().statistics {
            eprintln!("skipping: the driver reports no pipeline statistics");
            return Ok(());
        }
        let bench = Bench::new(&device)?;
        let out = Arc::new(Buffer::new(&device, 4)?);
        let sample = bench.sample(1, 4, &mut |r, _| {
            bench.empty.dispatch(r, &[out.buffer], &[], [1, 1, 1]);
            r.retain(out.clone());
            Ok(())
        })?;
        let names: Vec<&str> = sample.pipelines.iter().map(|(name, _)| *name).collect();
        assert_eq!(names, ["bench_empty"]);
        let summary = sample.pipelines[0].1.first().map(Executable::summary);
        eprintln!("bench_empty: {summary:?}");
        assert!(summary.is_some_and(|s| !s.is_empty()));
        Ok(())
    }

    // Run 70 of the Qwen4 speed log through the kit: host-to-device copies (as staging uncached experts does) running
    // beside a memory-bound and a compute-bound kernel, on another compute queue and on the transfer queue, against
    // the kernels alone; alternated rounds
    #[test]
    #[ignore = "benchmark"]
    fn replay_copies_beside_kernels() -> Result<()> {
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        const STAGED_BYTES: usize = 64 << 20;
        const ROUNDS: usize = 3;
        const REPS: usize = 40;
        if device.streams() < 2 {
            eprintln!("skipping: one compute queue");
            return Ok(());
        }
        let bench = Bench::new(&device)?;
        let host = Arc::new(Buffer::host(&device, STAGED_BYTES)?);
        let staged = Arc::new(Buffer::new(&device, STAGED_BYTES)?);
        let src = Arc::new(Buffer::new(&device, READ_BYTES)?);
        let sink = Arc::new(Buffer::new(&device, COPY_BYTES)?);
        let read = |r: &Recorder<'_>, _| {
            bench.read.dispatch(
                r,
                &[src.buffer, sink.buffer],
                &push_bytes(&[(READ_BYTES / 16) as u32, NEVER]),
                [STREAM_GROUPS, 1, 1],
            );
            r.retain(src.clone());
            r.retain(sink.clone());
            Ok(())
        };
        let fma = |r: &Recorder<'_>, _| {
            bench.fma.dispatch(
                r,
                &[sink.buffer],
                &push_bytes(&[FMA_ITERATIONS, NEVER]),
                [FMA_GROUPS, 1, 1],
            );
            r.retain(sink.clone());
            Ok(())
        };
        // copies on `transfer` (else another compute queue) until `stop`, the copies' GB/s returned
        let copying = |transfer: bool, stop: &std::sync::atomic::AtomicBool| -> Result<f64> {
            let _scope = if transfer {
                device.transfer_scope(1)
            } else {
                device.stream_scope(1)
            };
            let (start, mut bytes) = (std::time::Instant::now(), 0usize);
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                device.submit(|r| {
                    r.copy(host.buffer, 0, staged.buffer, 0, STAGED_BYTES as u64);
                    r.retain(host.clone());
                    r.retain(staged.clone());
                    Ok(())
                })?;
                bytes += STAGED_BYTES;
            }
            Ok(bytes as f64 / start.elapsed().as_secs_f64() / 1e9)
        };
        type Kernel<'k> = &'k dyn Fn(&Recorder<'_>, usize) -> Result<()>;
        let kernels: [(&str, Kernel<'_>); 2] = [("read 256 MB", &read), ("fma", &fma)];
        for (name, kernel) in kernels {
            let mut times = [const { Vec::new() }; 3];
            let mut copy_gbps = [0.0; 3];
            for round in 0..ROUNDS {
                for mode in 0..3 {
                    let mode = if round % 2 == 0 { mode } else { 2 - mode };
                    let stop = std::sync::atomic::AtomicBool::new(false);
                    let (ns, gbps) = std::thread::scope(|scope| -> Result<(f64, f64)> {
                        let background =
                            (mode > 0).then(|| scope.spawn(|| copying(mode == 2, &stop)));
                        let ns = bench.time(2, REPS, |r, i| kernel(r, i));
                        stop.store(true, std::sync::atomic::Ordering::Relaxed);
                        let gbps = background
                            .map(|b| b.join().expect("copy thread"))
                            .transpose()?
                            .unwrap_or(0.0);
                        Ok((ns?, gbps))
                    })?;
                    times[mode].push(ns);
                    copy_gbps[mode] = gbps;
                }
            }
            let median = |v: &mut Vec<f64>| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            let alone = median(&mut times[0]);
            for (mode, label) in [
                "alone",
                "copies on a compute queue",
                "copies on the transfer queue",
            ]
            .iter()
            .enumerate()
            {
                let ns = median(&mut times[mode]);
                eprintln!(
                    "{name}, {label}: {:.1} us (x{:.2}), copies {:.1} GB/s",
                    ns / 1e3,
                    ns / alone,
                    copy_gbps[mode]
                );
            }
        }
        Ok(())
    }

    // the device's peaks are positive and in the range of any GPU, every matrix unit the driver lists is measured or
    // says why not, the host's side is measured, and a dispatch's floor is microseconds at most
    #[test]
    fn roofline_and_floor_measure_the_device() -> Result<()> {
        let options = crate::Options {
            cooperative_matrix: Some(32),
            ..Default::default()
        };
        let device = match Device::open(0, &options) {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let bench = Bench::new(&device)?;
        let roofline = bench.roofline()?;
        let floor = bench.floor(256)?;
        eprintln!(
            "{}: {roofline}\nfloor {:.2} us a dispatch",
            device.device_name(),
            floor / 1e3
        );
        assert!(roofline.copy_gbps > 1.0 && roofline.copy_gbps < 100_000.0);
        assert!(roofline.read_gbps > 1.0 && roofline.read_gbps < 100_000.0);
        assert!(roofline.fma_tflops > 0.01 && roofline.fma_tflops < 10_000.0);
        assert!(roofline.dot_tops.is_some_and(|t| t > 0.01 && t < 100_000.0));
        let listed = device
            .cooperative_matrix_shapes()
            .iter()
            .any(|p| p.scope == vk::ScopeKHR::SUBGROUP);
        assert_eq!(
            !roofline.matrix.is_empty(),
            device.features().cooperative_matrix && listed
        );
        for m in &roofline.matrix {
            if let Ok(rate) = m.rate {
                assert!(rate > 0.01 && rate < 100_000.0, "{}: {rate}", m.unit);
            }
        }
        let host = &roofline.host;
        for gbps in [
            host.upload_gbps,
            host.download_gbps,
            host.shader_read_gbps,
            host.memcpy_gbps,
        ] {
            assert!(gbps > 0.1 && gbps < 100_000.0, "{host:?}");
        }
        assert!(floor > 0.0 && floor < 1e5, "{floor} ns");
        Ok(())
    }

    // a copy compared with itself checks clean; a copy one word short is caught by the check; a copy into rotating
    // outputs, which needs no barrier between repetitions, is flagged; two chained copies, a barrier within each
    // repetition but the same between, are not
    #[test]
    fn a_comparison_checks_probes_and_barriers() -> Result<()> {
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        const BYTES: usize = 1 << 20;
        let bench = Bench::new(&device)?;
        let pattern: Vec<u8> = (0..BYTES).map(|i| (i * 7 % 251) as u8).collect();
        let src = Arc::new(Buffer::with_bytes(&device, &pattern)?);
        let outs = (0..4)
            .map(|_| Buffer::new(&device, BYTES).map(Arc::new))
            .collect::<Result<Vec<_>>>()?;
        let words = (BYTES / 16) as u32;
        let copy_from = |r: &Recorder<'_>, from: &Arc<Buffer>, dst: &Arc<Buffer>, count: u32| {
            bench.copy.dispatch(
                r,
                &[from.buffer, dst.buffer],
                &count.to_ne_bytes(),
                [STREAM_GROUPS, 1, 1],
            );
            r.retain(from.clone());
            r.retain(dst.clone());
        };
        let copy = |r: &Recorder<'_>, dst: &Arc<Buffer>, count: u32| copy_from(r, &src, dst, count);
        let error = |dst: &Arc<Buffer>| -> Result<f64> {
            let got = dst.read()?;
            Ok(got.iter().zip(&pattern).filter(|(a, b)| a != b).count() as f64)
        };
        let clear = |dst: &Arc<Buffer>| {
            device.submit(|r| {
                r.fill(dst.buffer, BYTES as u64, 0);
                Ok(())
            })
        };
        let mut variants = vec![
            Variant::new("copy", |r, _| {
                copy(r, &outs[0], words);
                Ok(())
            })
            .checked(|| error(&outs[0])),
            Variant::new("copy, one word short", |r, _| {
                copy(r, &outs[1], words - 1);
                Ok(())
            })
            .checked(|| error(&outs[1]))
            .mutant(),
            Variant::new("copy, rotating outputs", |r, i| {
                copy(r, &outs[i % 2], words);
                Ok(())
            }),
            Variant::new("copy, then copy that", |r, _| {
                copy(r, &outs[2], words);
                copy_from(r, &outs[2], &outs[3], words);
                Ok(())
            })
            .checked(|| error(&outs[3])),
        ];
        clear(&outs[1])?;
        let opts = Compare {
            rounds: 2,
            warmup: 2,
            reps: 8,
            tolerance: 0.0,
            serial: false,
        };
        let comparison = bench.compare(&mut variants, &opts)?;
        eprint!("{comparison}");
        let probes = |text: &str| {
            comparison
                .problems
                .iter()
                .filter(|p| p.contains(text))
                .count()
        };
        assert_eq!(comparison.outcomes[0].error, Some(0.0));
        assert!(comparison.outcomes[1].error.is_some_and(|e| e > 0.0));
        assert_eq!(probes("misses break probe"), 0, "{:?}", comparison.problems);
        assert_eq!(probes("fails its check"), 0, "{:?}", comparison.problems);
        assert_eq!(
            probes("between repetitions"),
            1,
            "{:?}",
            comparison.problems
        );
        assert!(
            comparison
                .problems
                .iter()
                .all(|p| !(p.contains("then copy") && p.contains("between repetitions"))),
            "{:?}",
            comparison.problems
        );
        assert_eq!(comparison.outcomes[3].barriers_within, 1.0);
        assert_eq!(comparison.outcomes[0].barriers_within, 0.0);
        assert_eq!(
            comparison.outcomes[1].samples.len(),
            0,
            "a probe is not timed"
        );
        assert_eq!(comparison.outcomes[0].samples.len(), 2);
        Ok(())
    }
}

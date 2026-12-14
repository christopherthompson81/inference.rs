use std::path::Path;
use std::sync::Arc;

use crate::{
    Bench, GpuState, Pipeline, Recorder, Result, Roofline, Target, Telemetry, Unit, compile_for,
};

/// The probes a kernel opts into by honouring these defines in its source: each stubs out one kind of access, so the
/// time it saves is what that access costs. Timing only; a probed kernel's results are wrong. A stub must stay
/// unknown to the compiler (from an index, not a constant), or the work on it folds away and its saving with it.
pub const PROBES: [(&str, &str); 3] = [
    ("weights", "PROBE_NO_W"),
    ("activations", "PROBE_NO_X"),
    ("writes", "PROBE_NO_Y"),
];

// alternated rounds: under 5 a 95% interval on a probe's paired ratio is too wide to read (t at 2 degrees is 4.3)
const ROUNDS: usize = 5;
// the build's rounds spread past this share of its median: a round ran off the others (a clock still ramping)
const NOISY_SPREAD: f64 = 0.2;
// achieved share of the read roofline from which a kernel is bandwidth bound, and of its unit's peak compute bound
const MEMORY_BOUND: f64 = 0.75;
const COMPUTE_BOUND: f64 = 0.75;
// a share past this reads faster than the measured roofline allows: the roofline was measured slow (another process on
// the GPU, a held-down clock), and every share read against it is wrong
const PAST_ROOFLINE: f64 = 1.1;
// a kernel within this many chained-dispatch floors of nothing is bound by dispatch and barrier cost
const FLOOR_BOUND: f64 = 2.0;
// a probe saving less than this share of the time leaves its access off the verdict
const NOTABLE_SAVING: f64 = 0.1;
// one workgroup alone taking this share of the whole dispatch's time: its own chain bounds the dispatch
pub(crate) const CHAIN_BOUND: f64 = 0.6;
// one workgroup alone past this multiple of the whole dispatch did more than its share: the kernel strides over the
// grid, handing the cut workgroups' work to the one left, and the probe says nothing of its chain
pub(crate) const GRID_STRIDED: f64 = 1.5;

/// A kernel's limiter, from its time against the roofline and the dispatch floor and from what each probe saves.
#[derive(Clone, Debug)]
pub struct Diagnosis {
    pub ns: f64,
    pub floor_ns: f64,
    /// The bytes it moves a repetition (its traffic where declared, else its useful bytes) over its time, against the
    /// device's read bandwidth.
    pub read_share: f64,
    /// Its useful bytes' share, where a declared traffic passes them.
    pub useful_share: Option<f64>,
    /// The device's read bandwidth it was read against.
    pub read_gbps: f64,
    /// Its multiply-adds' unit, their rate over its time against that unit's peak, and the peak (TFLOPS), where it
    /// declared them and the unit was measured.
    pub compute: Option<Compute>,
    /// Each probe's name and GPU nanoseconds.
    pub probes: Vec<(&'static str, f64)>,
    /// Each probe's time over the build's, round by round, with its 95% interval (in `probes`' order).
    pub probe_ratios: Vec<Option<crate::Ratio>>,
    /// The build's samples' range as a share of its median, over the rounds.
    pub spread: f64,
    pub verdict: String,
    /// What makes its timings untrustworthy (a slowed or idle clock right after one).
    pub problems: Vec<String>,
    /// One workgroup's and one wave's time against the whole grid's, where the dispatch has more than one.
    pub grid: Option<Grid>,
    // whether the verdict is the probes' or occupancy's, which a workgroup's chain (`grid`) overrides
    open: bool,
    /// The hardware counters while it replayed ([`Bench::counters`]), or why there are none; asked for by
    /// [`crate::COUNTERS_ENV`].
    pub counters: Option<std::result::Result<crate::Counters, String>>,
}

/// A dispatch's grid cut down: its workgroups, one workgroup's GPU time alone, and one wave's (the workgroups its compute
/// units hold at once, and their time) where the grid passes a wave and the residency is known.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub groups: u64,
    pub one_ns: f64,
    pub wave: Option<(u64, f64)>,
}

/// A kernel's compute against its unit's peak.
#[derive(Clone, Copy, Debug)]
pub struct Compute {
    pub unit: Unit,
    pub share: f64,
    pub peak_tflops: f64,
}

impl Diagnosis {
    fn new(
        ns: f64,
        floor_ns: f64,
        read_gbps: f64,
        read_share: f64,
        compute: Option<Compute>,
        probes: Vec<(&'static str, f64)>,
    ) -> Self {
        let costliest = probes
            .iter()
            .map(|&(name, probe_ns)| (name, 1.0 - probe_ns / ns))
            .max_by(|a, b| a.1.total_cmp(&b.1));
        let mut open = false;
        let verdict = if ns < FLOOR_BOUND * floor_ns {
            "dispatch: within two dispatch floors; fuse it into a neighbour".to_owned()
        } else if read_share > PAST_ROOFLINE {
            format!(
                "unknown: {:.0}% of a read roofline of {read_gbps:.0} GB/s, which was measured slow; rerun with the GPU \
                 to itself",
                100.0 * read_share
            )
        } else if read_share >= MEMORY_BOUND {
            format!("memory: {:.0}% of the read roofline", 100.0 * read_share)
        } else if let Some(c) = compute.filter(|c| c.share > PAST_ROOFLINE) {
            format!(
                "unknown: {:.0}% of its {} peak ({:.1} TFLOPS); check its declared multiply-adds and unit",
                100.0 * c.share,
                c.unit,
                c.peak_tflops
            )
        } else if let Some(c) = compute.filter(|c| c.share >= COMPUTE_BOUND) {
            format!(
                "compute: {:.0}% of its {} peak ({:.1} TFLOPS); a faster unit or fewer multiply-adds",
                100.0 * c.share,
                c.unit,
                c.peak_tflops
            )
        } else {
            open = true;
            match costliest {
                Some((name, saving))
                    if saving >= NOTABLE_SAVING && !PROBES.iter().any(|p| p.0 == name) =>
                {
                    format!(
                        "work on {name}: {:.0}% of the time, at {:.0}% of the read roofline; less of it, or overlapped",
                        100.0 * saving,
                        100.0 * read_share
                    )
                }
                Some((name, saving)) if saving >= NOTABLE_SAVING => format!(
                    "latency on {name}: {:.0}% of the time, at {:.0}% of the read roofline; more of them in flight \
                     a thread, or coalesced",
                    100.0 * saving,
                    100.0 * read_share
                ),
                _ => match compute {
                    Some(c) => format!(
                        "occupancy or issue: no access costs {:.0}% of the time, at {:.0}% of the read roofline and \
                         {:.0}% of its {} peak",
                        100.0 * NOTABLE_SAVING,
                        100.0 * read_share,
                        100.0 * c.share,
                        c.unit
                    ),
                    None => format!(
                        "compute or occupancy: no access costs {:.0}% of the time, at {:.0}% of the read roofline",
                        100.0 * NOTABLE_SAVING,
                        100.0 * read_share
                    ),
                },
            }
        };
        Self {
            ns,
            floor_ns,
            read_share,
            useful_share: None,
            read_gbps,
            compute,
            probes,
            probe_ratios: Vec::new(),
            spread: 0.0,
            verdict,
            problems: Vec::new(),
            grid: None,
            open,
            counters: None,
        }
    }

    // a workgroup alone near the whole dispatch's time says more than the probes: its chain, not the GPU, is the limit
    fn with_grid(mut self, grid: Grid) -> Self {
        let share = grid.one_ns / self.ns;
        if share > GRID_STRIDED {
            self.problems.push(format!(
                "one workgroup alone ran {share:.1}x the whole dispatch: the kernel strides over its grid, so the grid \
                 probe reads more work, not its chain"
            ));
        } else if self.open && grid.groups > 1 && share >= CHAIN_BOUND {
            self.verdict = format!(
                "chain: one workgroup alone takes {:.0}% of the {} workgroups' time; split each workgroup's work over \
                 more workgroups or threads (within one: {})",
                100.0 * share,
                grid.groups,
                self.verdict
            );
        }
        self.grid = Some(grid);
        self
    }
}

impl std::fmt::Display for Diagnosis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "  {:.2} us, {:.0}% of read ({:.0} GB/s), floor {:.2} us",
            self.ns / 1e3,
            100.0 * self.read_share,
            self.read_gbps,
            self.floor_ns / 1e3
        )?;
        if let Some(useful) = self.useful_share {
            write!(f, " (moved; its useful bytes {:.0}%)", 100.0 * useful)?;
        }
        if let Some(c) = self.compute {
            write!(
                f,
                ", {:.0}% of its {} peak ({:.1} TFLOPS)",
                100.0 * c.share,
                c.unit,
                c.peak_tflops
            )?;
        }
        if self.spread > 0.0 {
            write!(f, ", spread {:.1}%", 100.0 * self.spread)?;
        }
        for (i, (name, ns)) in self.probes.iter().enumerate() {
            match self.probe_ratios.get(i).copied().flatten() {
                Some(ratio) => write!(f, "; no {name} {:.2} us {}", ns / 1e3, ratio.percent())?,
                None => write!(
                    f,
                    "; no {name} {:.2} us ({:+.0}%)",
                    ns / 1e3,
                    100.0 * (ns / self.ns - 1.0)
                )?,
            }
        }
        if let Some(grid) = &self.grid {
            write!(
                f,
                "\n  grid: {} workgroups; one alone {:.2} us ({:.0}%)",
                grid.groups,
                grid.one_ns / 1e3,
                100.0 * grid.one_ns / self.ns
            )?;
            if let Some((groups, ns)) = grid.wave {
                write!(
                    f,
                    ", one wave of {groups} {:.2} us ({:.0}%)",
                    ns / 1e3,
                    100.0 * ns / self.ns
                )?;
            }
        }
        match &self.counters {
            Some(Ok(counters)) => write!(f, "\n{counters}")?,
            Some(Err(why)) => write!(f, "\n  counters: none ({why})")?,
            None => {}
        }
        write!(f, "\n  verdict: {}", self.verdict)?;
        for problem in &self.problems {
            write!(f, "\n  PROBLEM: {problem}")?;
        }
        Ok(())
    }
}

/// How [`Bench::diagnose`] builds and runs a kernel.
pub struct Subject<'a> {
    pub source: &'a Path,
    pub defines: &'a [(&'a str, &'a str)],
    /// The Vulkan version its builds compile for (1.3 for NV_cooperative_matrix2 kernels).
    pub target: Target,
    /// The subgroup size its builds require, as the shipped spec does (a matrix kernel's), or none.
    pub subgroup: Option<u32>,
    /// Its specialization constants 0, 1, ... as the shipped spec sets them (none: the shader's defaults).
    pub constants: &'a [u32],
    pub bindings: usize,
    pub push_bytes: u32,
    /// The bytes a repetition reads, for its share of the roofline.
    pub bytes: usize,
    /// The bytes a repetition actually moves where they pass `bytes` (tiles re-read per workgroup, partials written
    /// and read back), which the verdict reads instead; 0: `bytes`.
    pub traffic: usize,
    /// The multiply-adds a repetition does, for its share of its unit's peak (the unit its SPIR-V names); 0 leaves
    /// compute out.
    pub macs: usize,
    pub warmup: usize,
    pub reps: usize,
    /// The kernel's own probes beside [`PROBES`], `(name, define)`, each stubbing out a kind of work (a decode, the
    /// products) rather than an access: what each saves is that work's cost.
    pub work_probes: &'a [(&'static str, &'static str)],
}

// a subject's repetitions where it gives none
const SUBJECT_WARMUP: usize = 10;
const SUBJECT_REPS: usize = 40;

impl<'a> Subject<'a> {
    /// A subject built as `pipeline` was (its source, by [`crate::set_source_lookup`], Vulkan version, subgroup and
    /// specialization constants), with no work counted: set `bytes`, `macs` and the rest over it. None where the
    /// pipeline's source is not known.
    pub fn shipped(pipeline: &'a Pipeline) -> Option<Self> {
        let spec = &pipeline.spec;
        Some(Self {
            source: crate::record::source_of(spec.spirv)?,
            defines: &[],
            target: spec.target(),
            subgroup: spec.subgroup,
            constants: spec.value_slice(),
            bindings: spec.bindings,
            push_bytes: spec.push_bytes,
            bytes: 0,
            traffic: 0,
            macs: 0,
            warmup: SUBJECT_WARMUP,
            reps: SUBJECT_REPS,
            work_probes: &[],
        })
    }
}

impl Bench {
    /// `subject`'s limiter: the kernel built as given and once with each of [`PROBES`] defined, each run by `rep` (with
    /// the build to dispatch and the repetition's index) in alternated rounds, read against the roofline and floor.
    pub fn diagnose(
        &self,
        subject: &Subject<'_>,
        mut rep: impl FnMut(&Recorder<'_>, &Pipeline, usize) -> Result<()>,
    ) -> Result<Diagnosis> {
        let telemetry = Telemetry::new(self.device());
        self.warm_up(&telemetry)?;
        let roofline: Roofline = self.roofline()?;
        let floor_ns = self.floor(subject.reps)?;
        let name = subject
            .source
            .file_stem()
            .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        let mut builds: Vec<(&'static str, Arc<Pipeline>)> = Vec::with_capacity(PROBES.len() + 1);
        for &(probe, define) in std::iter::once(&("", ""))
            .chain(PROBES.iter())
            .chain(subject.work_probes)
        {
            let mut defines = subject.defines.to_vec();
            if !define.is_empty() {
                defines.push((define, ""));
            }
            let spirv = compile_for(subject.source, &defines, subject.target)?;
            let label = if probe.is_empty() {
                name.clone()
            } else {
                format!("{name}, no {probe}")
            };
            builds.push((
                probe,
                self.specialized_pipeline(
                    spirv,
                    subject.bindings,
                    subject.push_bytes,
                    label,
                    subject.subgroup,
                    subject.constants,
                )?,
            ));
        }
        let mut problems = Vec::new();
        let mut times = vec![Vec::with_capacity(ROUNDS); builds.len()];
        for round in 0..ROUNDS {
            let mut order: Vec<usize> = (0..builds.len()).collect();
            if round % 2 == 1 {
                order.reverse();
            }
            for b in order {
                let pipeline = &builds[b].1;
                let mut ns = self.time(subject.warmup, subject.reps, |r, i| rep(r, pipeline, i))?;
                let mut state = telemetry.sample();
                if state.as_ref().and_then(GpuState::problem).is_some()
                    && self.warm_up(&telemetry)?
                {
                    ns = self.time(subject.warmup, subject.reps, |r, i| rep(r, pipeline, i))?;
                    state = telemetry.sample();
                }
                times[b].push(ns);
                if let Some(problem) = state.as_ref().and_then(GpuState::problem) {
                    problems.push(format!("round {round}, {}: {problem}", pipeline.name()));
                }
            }
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let probe_ratios = times[1..]
            .iter()
            .map(|t| crate::paired_ratio(t, &times[0]))
            .collect();
        let spread = {
            let (lo, hi) = times[0]
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &t| {
                    (lo.min(t), hi.max(t))
                });
            (hi - lo) / median(&mut times[0].clone())
        };
        let ns = median(&mut times[0]);
        let probes = builds
            .iter()
            .zip(times.iter_mut())
            .skip(1)
            .map(|((probe, _), t)| (*probe, median(t)))
            .collect();
        let useful_share = subject.bytes as f64 / ns / roofline.read_gbps;
        let read_share = subject.traffic.max(subject.bytes) as f64 / ns / roofline.read_gbps;
        let unit = builds[0].1.unit();
        let compute = roofline
            .peaks(floor_ns)
            .compute(unit)
            .filter(|_| subject.macs > 0)
            .map(|peak_tflops| Compute {
                unit,
                share: 2.0 * subject.macs as f64 / ns / 1e3 / peak_tflops,
                peak_tflops,
            });
        let mut diagnosis = Diagnosis::new(
            ns,
            floor_ns,
            roofline.read_gbps,
            read_share,
            compute,
            probes,
        );
        diagnosis.probe_ratios = probe_ratios;
        diagnosis.spread = spread;
        if spread > NOISY_SPREAD {
            problems.push(format!(
                "its rounds spread {:.0}% of its median: a round ran off the others, and the probes' intervals say \
                 how far to trust them",
                100.0 * spread
            ));
        }
        if read_share > PAST_ROOFLINE {
            problems.push(format!(
                "it reads at {:.0}% of the measured read roofline ({:.0} GB/s): the roofline was measured slow",
                100.0 * read_share,
                roofline.read_gbps
            ));
        }
        diagnosis.useful_share = (subject.traffic > subject.bytes).then_some(useful_share);
        let pipeline = &builds[0].1;
        let time_capped =
            |cap: u64, rep: &mut dyn FnMut(&Recorder<'_>, &Pipeline, usize) -> Result<()>| {
                crate::pipeline::with_grid_cap(Some(cap), || {
                    self.time(subject.warmup, subject.reps, |r, i| rep(r, pipeline, i))
                })
            };
        let (one_ns, groups) = time_capped(1, &mut rep);
        if groups > 1 {
            let peaks = roofline.peaks(floor_ns);
            let wave = peaks
                .resident(&pipeline.footprint())
                .map(|(resident, _)| u64::from(resident) * u64::from(peaks.compute_units))
                .filter(|&wave| wave > 0 && wave < groups);
            let wave = match wave {
                Some(wave) => Some((wave, time_capped(wave, &mut rep).0?)),
                None => None,
            };
            diagnosis = diagnosis.with_grid(Grid {
                groups,
                one_ns: one_ns?,
                wave,
            });
        }
        if crate::counters::wanted() {
            let pipeline = &builds[0].1;
            diagnosis.counters =
                Some(self.counters(subject.warmup, subject.reps, &mut |r, i| {
                    rep(r, pipeline, i)
                })?);
        }
        problems.append(&mut diagnosis.problems);
        diagnosis.problems = problems;
        Ok(diagnosis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // the verdict's order: the floor, then bandwidth, then the costliest probe (an access's or a kind of work's), else
    // compute
    #[test]
    fn verdicts_follow_the_floor_the_roofline_and_the_probes() {
        let probes = |w, x, y| vec![("weights", w), ("activations", x), ("writes", y)];
        let floor = Diagnosis::new(
            1500.0,
            1000.0,
            900.0,
            0.1,
            None,
            probes(1400.0, 1400.0, 1400.0),
        );
        assert!(floor.verdict.starts_with("dispatch"), "{}", floor.verdict);
        let memory = Diagnosis::new(
            10_000.0,
            1000.0,
            900.0,
            0.9,
            None,
            probes(5000.0, 9000.0, 9900.0),
        );
        assert!(memory.verdict.starts_with("memory"), "{}", memory.verdict);
        // a roofline measured beside another process: the kernel's share past it says nothing of the kernel
        let slow_roofline = Diagnosis::new(
            60_000.0,
            1000.0,
            15.0,
            4.67,
            None,
            probes(60_000.0, 60_000.0, 60_000.0),
        );
        assert!(
            slow_roofline.verdict.starts_with("unknown"),
            "{}",
            slow_roofline.verdict
        );
        let activations = Diagnosis::new(
            10_000.0,
            1000.0,
            900.0,
            0.4,
            None,
            probes(9500.0, 6000.0, 9900.0),
        );
        assert!(
            activations.verdict.starts_with("latency on activations"),
            "{}",
            activations.verdict
        );
        let mut with_work = probes(9500.0, 9000.0, 9900.0);
        with_work.push(("decode", 6000.0));
        let work = Diagnosis::new(10_000.0, 1000.0, 900.0, 0.4, None, with_work);
        assert!(
            work.verdict.starts_with("work on decode"),
            "{}",
            work.verdict
        );
        let compute = Diagnosis::new(
            10_000.0,
            1000.0,
            900.0,
            0.2,
            None,
            probes(9500.0, 9600.0, 9900.0),
        );
        assert!(
            compute.verdict.starts_with("compute"),
            "{}",
            compute.verdict
        );
        // declared multiply-adds at 80% of their matrix unit's peak are compute bound; at 30% with no costly access,
        // issue or occupancy; past the peak, the declaration is suspect
        let unit = Unit::Matrix {
            operand: crate::Element::F16,
            accumulator: crate::Element::F32,
        };
        let at = |share| {
            Some(Compute {
                unit,
                share,
                peak_tflops: 70.0,
            })
        };
        let quiet = || probes(9800.0, 9800.0, 9900.0);
        let bound = Diagnosis::new(10_000.0, 1000.0, 900.0, 0.2, at(0.8), quiet());
        assert!(
            bound.verdict.starts_with("compute: 80%"),
            "{}",
            bound.verdict
        );
        let issue = Diagnosis::new(10_000.0, 1000.0, 900.0, 0.2, at(0.3), quiet());
        assert!(issue.verdict.starts_with("occupancy"), "{}", issue.verdict);
        let past = Diagnosis::new(10_000.0, 1000.0, 900.0, 0.2, at(2.0), quiet());
        assert!(past.verdict.starts_with("unknown"), "{}", past.verdict);
        // a workgroup alone near the whole grid's time: its chain bounds the dispatch, ahead of the probes; a bound
        // verdict stays; one alone far past the whole is a grid-stride kernel, flagged and never read as a chain
        let grid = |one_ns| Grid {
            groups: 64,
            one_ns,
            wave: None,
        };
        let chain =
            Diagnosis::new(10_000.0, 1000.0, 900.0, 0.1, None, quiet()).with_grid(grid(9000.0));
        assert!(
            chain
                .verdict
                .starts_with("chain: one workgroup alone takes 90%"),
            "{}",
            chain.verdict
        );
        let wide =
            Diagnosis::new(10_000.0, 1000.0, 900.0, 0.1, None, quiet()).with_grid(grid(500.0));
        assert!(
            wide.verdict.starts_with("compute or occupancy"),
            "{}",
            wide.verdict
        );
        let memory =
            Diagnosis::new(10_000.0, 1000.0, 900.0, 0.9, None, quiet()).with_grid(grid(9000.0));
        assert!(memory.verdict.starts_with("memory"), "{}", memory.verdict);
        let strided =
            Diagnosis::new(10_000.0, 1000.0, 900.0, 0.1, None, quiet()).with_grid(grid(300_000.0));
        assert!(!strided.verdict.starts_with("chain"), "{}", strided.verdict);
        assert!(
            strided.problems.iter().any(|p| p.contains("strides")),
            "{:?}",
            strided.problems
        );
    }

    // the grid probe: a few workgroups of a long dependent chain read as chain-bound; many short ones do not
    #[cfg(feature = "device-tests")]
    #[test]
    fn the_grid_probe_tells_a_workgroups_chain_from_a_full_gpu() -> Result<()> {
        let device = match crate::Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        const FEW: (u32, u32) = (8, 1 << 16);
        const MANY: (u32, u32) = (8192, 4096);
        let bench = Bench::new(&device)?;
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/tests/chain.comp");
        let subject = Subject {
            source: &source,
            defines: &[],
            target: Target::default(),
            subgroup: None,
            constants: &[],
            bindings: 1,
            push_bytes: 8,
            bytes: 0,
            traffic: 0,
            macs: 0,
            warmup: 3,
            reps: 10,
            work_probes: &[],
        };
        let mut verdicts = Vec::new();
        for (groups, iterations) in [FEW, MANY] {
            let dst = Arc::new(crate::Buffer::new(&device, 4 * 256 * groups as usize)?);
            let push: Vec<u8> = [iterations, u32::MAX]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            let diagnosis = bench.diagnose(&subject, |r, pipeline, _| {
                pipeline.dispatch(r, &[dst.buffer], &push, [groups, 1, 1]);
                r.retain(dst.clone());
                Ok(())
            })?;
            eprintln!("{groups} workgroups:\n{diagnosis}");
            assert_eq!(diagnosis.grid.map(|g| g.groups), Some(u64::from(groups)));
            verdicts.push(diagnosis.verdict);
        }
        assert!(verdicts[0].starts_with("chain"), "{verdicts:?}");
        assert!(!verdicts[1].starts_with("chain"), "{verdicts:?}");
        Ok(())
    }

    // a kernel's own work probe is built, timed and named in the verdict when its work is what the time goes to
    #[cfg(feature = "device-tests")]
    #[test]
    fn a_work_probe_names_the_work_that_bounds_a_kernel() -> Result<()> {
        let device = match crate::Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        const BYTES: usize = 4 << 20;
        const GROUPS: u32 = 1024;
        let bench = Bench::new(&device)?;
        let src = Arc::new(crate::Buffer::with_bytes(&device, &vec![1u8; BYTES])?);
        let dst = Arc::new(crate::Buffer::new(&device, 4 * 256 * GROUPS as usize)?);
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/tests/probed.comp");
        let subject = Subject {
            source: &source,
            defines: &[],
            target: Target::default(),
            subgroup: None,
            constants: &[],
            bindings: 2,
            push_bytes: 8,
            bytes: BYTES,
            traffic: 0,
            macs: 0,
            warmup: 5,
            reps: 20,
            work_probes: &[("fma", "PROBE_NO_FMA")],
        };
        let push: Vec<u8> = [(BYTES / 16) as u32, u32::MAX]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let diagnosis = bench.diagnose(&subject, |r, pipeline, _| {
            pipeline.dispatch(r, &[src.buffer, dst.buffer], &push, [GROUPS, 1, 1]);
            r.retain(src.clone());
            r.retain(dst.clone());
            Ok(())
        })?;
        eprintln!("{diagnosis}");
        let fma = diagnosis
            .probes
            .iter()
            .find(|p| p.0 == "fma")
            .expect("the work probe was timed");
        assert!(fma.1 < 0.5 * diagnosis.ns, "{diagnosis}");
        assert!(diagnosis.verdict.starts_with("work on fma"), "{diagnosis}");
        Ok(())
    }
}

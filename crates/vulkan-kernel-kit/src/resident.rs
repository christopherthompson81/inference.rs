//! How many workgroups of a pipeline a compute unit holds at once, at run time: the unit's limits (its shared memory
//! by a probe, its invocations and registers from the driver) against the pipeline's footprint (the driver's
//! statistics, captured for a spec built with [`crate::PipelineSpec::resident`]).

#[cfg(feature = "residency")]
use std::path::PathBuf;
#[cfg(feature = "residency")]
use std::sync::Arc;

use crate::Footprint;
#[cfg(feature = "residency")]
use crate::{Device, Pipeline, PipelineSpec, Result};

#[cfg(feature = "residency")]
pub(crate) mod shaders {
    include!(concat!(env!("OUT_DIR"), "/runtime_shaders.rs"));
}

// the probe's shared-memory sizes, as divisors of the device's largest workgroup allocation
#[cfg(feature = "residency")]
const RESIDENCY_DIVISORS: [u32; 7] = [1, 2, 3, 4, 6, 8, 16];
// the most workgroups a unit the probe tries, and its chain's length
#[cfg(feature = "residency")]
const RESIDENCY_MAX: u32 = 32;
#[cfg(feature = "residency")]
const RESIDENCY_ITERATIONS: u32 = 4096;
// a grid this much slower than one workgroup a unit has run past what fits
#[cfg(feature = "residency")]
const RESIDENCY_STEP: f64 = 1.5;
// the timings a grid the probe compares
#[cfg(feature = "residency")]
const RESIDENCY_ROUNDS: usize = 7;
// dispatches thrown away first: a new pipeline's first two report a fraction of their time on RADV
#[cfg(feature = "residency")]
const RESIDENCY_WARMUP: usize = 2;
// probes tried for two in a row that agree
#[cfg(feature = "residency")]
const RESIDENCY_PROBES: usize = 4;
// a push value the probe's chain never reaches, so it never writes
#[cfg(feature = "residency")]
const NEVER: u32 = u32::MAX;
#[cfg(feature = "residency")]
const PROBE_GROUP_THREADS: u32 = 32;
// NVIDIA allocates a warp's registers in blocks of this many, partitioned across 4 SM sub-partitions
const NVIDIA_REGISTER_BLOCK: u32 = 256;
const NVIDIA_SM_PARTITIONS: u32 = 4;
#[cfg(feature = "residency")]
pub(crate) const NVIDIA_SM_REGISTERS: u32 = 65536;
#[cfg(feature = "residency")]
pub(crate) const NVIDIA_VENDOR_ID: u32 = 0x10de;
const WARP: u32 = 32;
#[cfg(feature = "residency")]
const CACHE_DIR: &str = "vulkan-kernel-kit";
// raised when the probe changes, so that what an earlier one measured is not read
#[cfg(feature = "residency")]
const PROBE_VERSION: u32 = 2;

/// A compute unit's limits on the workgroups it holds at once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitLimits {
    /// Workgroups of 32 invocations that fit at once by their shared memory (bytes, workgroups), measured; the
    /// smallest size's count is the unit's workgroup limit.
    pub residency: Vec<(u32, u32)>,
    /// Invocations and 32-bit registers at once (0: unknown).
    pub unit_threads: u32,
    pub unit_registers: u32,
}

impl UnitLimits {
    /// The workgroups of `footprint` a unit holds at once, and what limits them: its invocations, registers, shared
    /// memory, or the unit's workgroup limit. None without the footprint's statistics or a measured residency.
    pub fn resident(&self, footprint: &Footprint) -> Option<(u32, &'static str)> {
        resident(
            &self.residency,
            self.unit_threads,
            self.unit_registers,
            footprint,
        )
    }
}

pub(crate) fn resident(
    residency: &[(u32, u32)],
    unit_threads: u32,
    unit_registers: u32,
    footprint: &Footprint,
) -> Option<(u32, &'static str)> {
    let threads = footprint.threads?;
    let shared = footprint.shared?;
    let (smallest, most) = *residency.iter().min_by_key(|r| r.0)?;
    let mut best = (most, "the unit's workgroup limit");
    if shared > smallest {
        // the probe's next size up: a conservative count
        let fit = residency
            .iter()
            .filter(|r| r.0 >= shared)
            .min_by_key(|r| r.0)?;
        if fit.1 < best.0 {
            best = (fit.1, "shared memory");
        }
    }
    if unit_threads > 0 {
        let by_threads = unit_threads / threads;
        if by_threads < best.0 {
            best = (by_threads, "invocations");
        }
    }
    if let (true, Some(registers)) = (unit_registers > 0, footprint.registers) {
        let warp = (registers * WARP).div_ceil(NVIDIA_REGISTER_BLOCK) * NVIDIA_REGISTER_BLOCK;
        let warps = threads.div_ceil(WARP);
        let partition_warps = (unit_registers / NVIDIA_SM_PARTITIONS) / warp.max(1);
        let by_registers = (partition_warps * NVIDIA_SM_PARTITIONS) / warps;
        if by_registers < best.0 {
            best = (by_registers, "registers");
        }
    }
    (best.0 > 0).then_some(best)
}

#[cfg(feature = "residency")]
impl Device {
    /// The compute unit's limits, probed once per device and driver and kept in the user's cache directory; None
    /// where the driver does not say how many units it has or the probe fails. The probe submits and waits, so not while
    /// recording: a context asks as it opens, and recordings read [`Self::known_unit_limits`].
    pub fn unit_limits(self: &Arc<Self>) -> Option<&UnitLimits> {
        self.unit_limits
            .get_or_init(|| {
                let residency = self.cached_residency().or_else(|| {
                    let (measured, settled) = settled(|| measure_residency(self)).ok()?;
                    if measured.is_empty() {
                        return None;
                    }
                    // a busy GPU's probes disagree: a later process, finding no file, asks again
                    if settled {
                        self.cache_residency(&measured);
                    }
                    Some(measured)
                })?;
                Some(UnitLimits {
                    residency,
                    unit_threads: self.unit_threads().unwrap_or(0),
                    unit_registers: if self.properties().vendor_id == NVIDIA_VENDOR_ID {
                        NVIDIA_SM_REGISTERS
                    } else {
                        0
                    },
                })
            })
            .as_ref()
    }

    /// [`Self::unit_limits`] where they were asked for already, never probing: safe while recording.
    pub fn known_unit_limits(&self) -> Option<&UnitLimits> {
        self.unit_limits.get()?.as_ref()
    }

    // the file the probe's result lives in: one a device and driver version
    fn residency_file(&self) -> Option<PathBuf> {
        let properties = self.properties();
        let name: String = self
            .device_name()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        crate::pipeline::user_cache().map(|dir| {
            dir.join(CACHE_DIR).join(format!(
                "residency{PROBE_VERSION}-{:x}-{name}-{:x}.txt",
                properties.vendor_id, properties.driver_version
            ))
        })
    }

    fn cached_residency(&self) -> Option<Vec<(u32, u32)>> {
        let text = std::fs::read_to_string(self.residency_file()?).ok()?;
        let residency: Vec<(u32, u32)> = text
            .lines()
            .filter_map(|line| {
                let (bytes, groups) = line.split_once(' ')?;
                Some((bytes.parse().ok()?, groups.parse().ok()?))
            })
            .collect();
        (!residency.is_empty()).then_some(residency)
    }

    // best effort: an unwritable cache only costs the next process the probe
    fn cache_residency(&self, residency: &[(u32, u32)]) {
        let Some(path) = self.residency_file() else {
            return;
        };
        let text: String = residency
            .iter()
            .map(|(b, g)| format!("{b} {g}\n"))
            .collect();
        let _ = path
            .parent()
            .map(std::fs::create_dir_all)
            .transpose()
            .and_then(|_| std::fs::write(&path, text));
    }
}

#[cfg(feature = "residency")]
impl Pipeline {
    /// Its workgroups a compute unit holds at once on `device`, cached per pipeline, where its spec asked for the
    /// driver's statistics ([`PipelineSpec::resident`]) and the unit's limits are known. Returns `None` for specs
    /// built without `.resident()` even when profiling or `VULKAN_KIT_STATISTICS` captured statistics, so profiling
    /// cannot silently alter dispatch behavior. It never probes, so a recording may ask: None until
    /// [`Device::unit_limits`] has.
    pub fn workgroups_a_unit(&self, device: &Arc<Device>) -> Option<u32> {
        if !self.resident_requested {
            return None;
        }
        let limits = device.known_unit_limits()?;
        *self
            .resident_groups
            .get_or_init(|| limits.resident(&self.footprint).map(|(groups, _)| groups))
    }
}

// `probe`'s result once two in a row agree, or its last after RESIDENCY_PROBES; and whether they agreed
#[cfg(feature = "residency")]
fn settled<T: PartialEq>(mut probe: impl FnMut() -> Result<T>) -> Result<(T, bool)> {
    let mut last = probe()?;
    for _ in 1..RESIDENCY_PROBES {
        let next = probe()?;
        if next == last {
            return Ok((next, true));
        }
        last = next;
    }
    Ok((last, false))
}

// a dispatch's time undisturbed, of several timings: near the fastest, since other work on the GPU only adds to them,
// but not the fastest, which on RADV is now and then a fraction of the time taken
#[cfg(feature = "residency")]
fn undisturbed(mut times: [f64; RESIDENCY_ROUNDS]) -> f64 {
    times.sort_by(f64::total_cmp);
    times[1]
}

#[cfg(feature = "residency")]
/// Workgroups of 32 invocations holding each probe size of shared memory that fit on a compute unit at once: a chain
/// timed at k workgroups a unit steps up once k passes what fits.
pub(crate) fn measure_residency(device: &Arc<Device>) -> Result<Vec<(u32, u32)>> {
    let Some(units) = device.compute_units() else {
        return Ok(Vec::new());
    };
    let max = device.properties().limits.max_compute_shared_memory_size;
    let out = Arc::new(crate::Buffer::new(
        device,
        (units * RESIDENCY_MAX * PROBE_GROUP_THREADS) as usize * 4,
    )?);
    let push: Vec<u8> = [RESIDENCY_ITERATIONS, NEVER]
        .iter()
        .flat_map(|w| w.to_ne_bytes())
        .collect();
    let timer = crate::Timer::new(device, 2)?;
    let cache = crate::PipelineCache::open(device)?;
    let mut fits = Vec::new();
    let mut built = Vec::new();
    for divisor in RESIDENCY_DIVISORS {
        let words = max / 4 / divisor;
        let constants: &'static [u32] = Box::leak(Box::new([words]));
        let spec =
            PipelineSpec::new(shaders::RESIDENCY, 1, 8, "residency_probe").constants(constants);
        let pipeline = cache
            .build_all(device, &[spec])?
            .pop()
            .expect("a pipeline a spec");
        let run = |k: u32| -> Result<f64> {
            device.submit(|r| {
                r.mark(&timer, 0);
                pipeline.dispatch(r, &[out.buffer], &push, [units * k, 1, 1]);
                r.mark(&timer, 1);
                r.retain(out.clone());
                Ok(())
            })?;
            device.synchronize()?;
            Ok(timer.read()?[1])
        };
        let time = |k: u32| -> Result<f64> {
            let mut times = [0.0; RESIDENCY_ROUNDS];
            for time in &mut times {
                *time = run(k)?;
            }
            Ok(undisturbed(times))
        };
        for _ in 0..RESIDENCY_WARMUP {
            run(1)?;
        }
        let one = time(1)?;
        let mut fit = RESIDENCY_MAX;
        for k in 2..=RESIDENCY_MAX {
            if time(k)? > RESIDENCY_STEP * one {
                fit = k - 1;
                break;
            }
        }
        fits.push((words * 4, fit));
        built.push(pipeline);
    }
    device.synchronize()?;
    cache.finish(device);
    for pipeline in &built {
        // SAFETY: the device is idle, and the probe's pipelines are never dispatched again
        unsafe { pipeline.destroy(device.raw()) };
    }
    Ok(fits)
}

#[cfg(all(test, feature = "device-tests"))]
mod tests {
    use super::*;

    // a probe-sized pipeline built resident reports what the probe measured for its size, and the cached limits read
    // back as measured
    #[test]
    fn a_resident_pipeline_reports_the_probes_count() -> Result<()> {
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let Some(limits) = device.unit_limits() else {
            eprintln!("skipping: the driver gives no compute unit count");
            return Ok(());
        };
        eprintln!("{limits:?}");
        assert!(!limits.residency.is_empty());
        // none is kept while other work on the GPU disturbs the probe
        if let Some(cached) = device.cached_residency() {
            assert_eq!(cached, limits.residency);
        }
        let Some(&(bytes, fit)) = limits.residency.iter().max_by_key(|r| r.0) else {
            unreachable!("non-empty")
        };
        let constants: &'static [u32] = Box::leak(Box::new([bytes / 4]));
        let spec = PipelineSpec::new(shaders::RESIDENCY, 1, 8, "residency_resident")
            .constants(constants)
            .resident();
        let cache = crate::PipelineCache::open(&device)?;
        let pipeline = cache
            .build_all(&device, &[spec])?
            .pop()
            .expect("a pipeline a spec");
        cache.finish(&device);
        let groups = pipeline.workgroups_a_unit(&device);
        // SAFETY: never dispatched
        unsafe { pipeline.destroy(device.raw()) };
        if device.executable_properties.is_none() {
            assert_eq!(groups, None, "no statistics, no count");
            return Ok(());
        }
        assert_eq!(
            groups,
            Some(fit),
            "the largest probe size's count, by its shared memory"
        );
        // a spec without `.resident()` must report None even if statistics were captured globally
        let plain_spec =
            PipelineSpec::new(shaders::RESIDENCY, 1, 8, "residency_plain").constants(constants);
        let cache = crate::PipelineCache::open(&device)?;
        let plain = cache
            .build_all(&device, &[plain_spec])?
            .pop()
            .expect("a pipeline a spec");
        cache.finish(&device);
        let plain_groups = plain.workgroups_a_unit(&device);
        // SAFETY: never dispatched
        unsafe { plain.destroy(device.raw()) };
        assert_eq!(plain_groups, None);
        Ok(())
    }

    // a card's first run has no measured residency on disk: asked while recording, the count is unknown rather than
    // probed, since the probe submits on the stream the recording holds
    #[test]
    fn a_first_recording_asks_without_probing() -> Result<()> {
        let home =
            std::env::temp_dir().join(format!("vulkan-kit-first-run-{}", std::process::id()));
        // SAFETY: nextest gives the test its own process, and no other thread runs yet
        unsafe { std::env::set_var("XDG_CACHE_HOME", &home) };
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let spec = PipelineSpec::new(shaders::RESIDENCY, 1, 8, "residency_first_run")
            .constants(&[1024])
            .resident();
        let cache = crate::PipelineCache::open(&device)?;
        let pipeline = cache
            .build_all(&device, &[spec])?
            .pop()
            .expect("a pipeline a spec");
        cache.finish(&device);
        let ask = || device.record(|_| Ok(pipeline.workgroups_a_unit(&device)));
        let before = ask()?;
        let measured = device.unit_limits().is_some();
        let stored = device.cached_residency().is_some();
        let after = ask()?;
        device.synchronize()?;
        // SAFETY: never dispatched
        unsafe { pipeline.destroy(device.raw()) };
        let _ = std::fs::remove_dir_all(&home);
        assert_eq!(before, None, "nothing was measured yet");
        assert!(measured || !stored);
        assert_eq!(
            after.is_some(),
            measured && device.executable_properties.is_some(),
            "an unknown count is asked again once the limits are measured"
        );
        Ok(())
    }
}

#[cfg(all(test, feature = "residency"))]
mod probe_tests {
    use super::*;

    #[test]
    fn a_probe_settles_once_two_in_a_row_agree() -> Result<()> {
        let run = |results: [u32; RESIDENCY_PROBES]| {
            let mut results = results.into_iter();
            settled(|| Ok(results.next().expect("no more probes than allowed")))
        };
        assert_eq!(run([2, 2, 9, 9])?, (2, true));
        assert_eq!(run([1, 2, 2, 9])?, (2, true));
        // apart, two that agree may both be chance
        assert_eq!(run([2, 1, 2, 3])?, (3, false));
        Ok(())
    }

    #[test]
    fn a_short_timing_is_not_the_undisturbed_one() {
        let times = [139.0, 16.5, 141.0, 280.0, 139.5, 140.0, 410.0];
        assert_eq!(undisturbed(times), 139.0);
    }
}

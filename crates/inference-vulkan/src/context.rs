use std::sync::{Arc, Mutex};

use vulkan_kernel_kit as kit;

use crate::Result;
use crate::kernels::{CoopKernels, Kernels, WeightEncoders};
use kit::vk;

// the matrix-core kernels' tiling assumes subgroups this wide
const COOP_SUBGROUP: u32 = 32;
// where compiled pipelines persist, under the user's cache directory
const PIPELINE_CACHE_DIR: &str = "inference-rs/vulkan";
/// Set to keep the int8 matrix-core prompt matmuls off (for A/B runs against the int8 dot product ones).
pub const NO_INT8_CM_ENV: &str = "INFERENCE_VULKAN_NO_INT8_CM";
/// Set to keep NVIDIA's cooperative matrix 2 kernels off (for A/B runs against the coopmat1 ones).
pub const NO_CM2_ENV: &str = "INFERENCE_VULKAN_NO_CM2";

/// Where prompt matmuls and attention may run on matrix cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixCores {
    Off,
    /// Everything on a discrete GPU, an iGPU's attention only: its matmuls lose to dp4a (a 780M's 2048-token prompt
    /// ran 10% slower on them) where its attention over a long cache gains 3.7x.
    Default,
    Any,
}

/// A decode activation's int8 blocks (quantize_q8_1's, at `s_off` in `blocks`) for `values` contiguous floats of `x`
/// from `x_off`: the same blocks whatever rows they make, rows being whole blocks; both buffers held, so the pool
/// cannot hand either out again while it is cached.
pub(crate) struct Quantized {
    x: Arc<crate::Buffer>,
    x_off: usize,
    values: usize,
    pub(crate) blocks: Arc<crate::Buffer>,
    pub(crate) s_off: usize,
    // the rows' residuals' blocks follow theirs
    residual: bool,
    // 0 for row-order q8_1 blocks; column count for tc_layout fragment-order blocks
    fragment_cols: usize,
}

/// The 32-value blocks a fused matvec's counters cover: a decode activation's at most.
pub(crate) const BLOCK_COUNTERS: usize =
    crate::kernels::FUSED_Q8_MAX / crate::kernels::BLOCK_VALUES;
// decode activations the cache keeps (a layer's input serves at most a few matvecs)
const QUANTIZED_KEPT: usize = 4;

type QuantizedCache = Arc<Mutex<Vec<Quantized>>>;

/// A Vulkan device ([`kit::Device`], which it derefs to) with the kernels' pipelines built on it.
pub struct Context {
    device: Arc<kit::Device>,
    pub(crate) kernels: Arc<Kernels>,
    pub(crate) encoders: Arc<WeightEncoders>,
    // the matrix-core kernels, on a device that has them
    pub(crate) coop: Option<Arc<CoopKernels>>,
    // the most workgroups the wide decode stream build takes at 16 positions (`ops::stream_wave`)
    pub(crate) stream_wave: usize,
    // the prompt matmuls take them too (prompt attention always does)
    coop_matmuls: bool,
    // decode activations already quantized, until something writes their buffer or their blocks'
    quantized: QuantizedCache,
    // each stream's per-block counters for fused matvecs (back to zero after each dispatch), made on first use
    block_counters: Vec<Mutex<Option<Arc<crate::Buffer>>>>,
}

impl std::ops::Deref for Context {
    type Target = kit::Device;

    fn deref(&self) -> &kit::Device {
        &self.device
    }
}

/// Appends commands to the stream's open command buffer; see [`Context::record`]. Each dispatch is ordered after the
/// ones before it. Derefs to the runtime's [`kit::Recorder`] for copies, fills and retains.
pub struct Recorder<'a> {
    raw: &'a kit::Recorder<'a>,
    pub(crate) context: &'a Context,
}

impl<'a> std::ops::Deref for Recorder<'a> {
    type Target = kit::Recorder<'a>;

    fn deref(&self) -> &kit::Recorder<'a> {
        self.raw
    }
}

impl Context {
    /// The preferred device ([`devices`](crate::devices)' first) that takes compute work and imports host memory.
    pub fn new() -> Result<Arc<Self>> {
        Self::with_matrix_cores(MatrixCores::Default)
    }

    /// [`Self::new`], with prompt matmuls on the device's matrix cores (VK_KHR_cooperative_matrix) where `mode` allows
    /// and the device has them.
    pub fn with_matrix_cores(mode: MatrixCores) -> Result<Arc<Self>> {
        Self::open(0, mode)
    }

    /// [`Self::with_matrix_cores`] on [`devices`](crate::devices)' `ordinal`th device.
    pub fn open(ordinal: usize, mode: MatrixCores) -> Result<Arc<Self>> {
        let coop = mode != MatrixCores::Off;
        kit::set_source_lookup(crate::shaders::source_of);
        let options = kit::Options {
            cooperative_matrix: coop.then_some(COOP_SUBGROUP),
            int8_cooperative_matrix: std::env::var_os(NO_INT8_CM_ENV).is_none(),
            cooperative_matrix2: !crate::shaders::MOE_MM_CM2_Q4_0_N128.is_empty()
                && std::env::var_os(NO_CM2_ENV).is_none(),
            pipeline_cache_dir: Some(PIPELINE_CACHE_DIR.into()),
        };
        let device = kit::Device::open(ordinal, &options)?;
        // probed here on a device and driver's first run: the recordings that read the limits cannot
        let _ = device.unit_limits();
        let features = device.features();
        let cache = kit::PipelineCache::open(&device)?;
        let built = Kernels::new(&device, &cache).and_then(|kernels| {
            let coop = features
                .cooperative_matrix
                .then(|| {
                    CoopKernels::new(
                        &device,
                        &cache,
                        features.subgroup_pinned.then_some(COOP_SUBGROUP),
                        features.cooperative_matrix2,
                        features.int8_matrix_depth,
                    )
                })
                .transpose();
            Ok((Arc::new(kernels), coop?.map(Arc::new)))
        });
        cache.finish(&device);
        let (kernels, coop) = built?;
        let encoders = Arc::new(WeightEncoders::default());
        let (held, held_coop, held_encoders) = (kernels.clone(), coop.clone(), encoders.clone());
        device.on_teardown(Box::new(move |raw| {
            // SAFETY: the device is idle and destroyed next, so nothing dispatches these again
            unsafe {
                held.destroy(raw);
                held_encoders.destroy(raw);
                if let Some(coop) = held_coop {
                    coop.destroy(raw);
                }
            }
        }));
        let quantized = QuantizedCache::default();
        let watched = quantized.clone();
        device.on_write(Box::new(move |buffer| forget(&watched, buffer)))?;
        let block_counters = (0..=device.streams()).map(|_| Mutex::new(None)).collect();
        let stream_wave = crate::ops::stream_wave(&device);
        Ok(Arc::new(Self {
            coop_matmuls: mode == MatrixCores::Any || !device.is_unified(),
            stream_wave,
            device,
            kernels,
            encoders,
            coop,
            quantized,
            block_counters,
        }))
    }

    /// The runtime device, which buffers are made on.
    pub fn device(&self) -> &Arc<kit::Device> {
        &self.device
    }

    /// Appends `record`'s commands to this thread's stream without waiting for them; see [`kit::Device::record`].
    pub fn record<T>(&self, record: impl FnOnce(&Recorder<'_>) -> Result<T>) -> Result<T> {
        self.device
            .record(|raw| record(&Recorder { raw, context: self }))
    }

    /// This context's recorder over `raw`, one the runtime handed out (as [`kit::Bench::time`] does).
    pub fn wrap<'a>(&'a self, raw: &'a kit::Recorder<'a>) -> Recorder<'a> {
        Recorder { raw, context: self }
    }

    /// [`Self::record`], then [`kit::Device::synchronize`].
    pub fn submit<T>(&self, record: impl FnOnce(&Recorder<'_>) -> Result<T>) -> Result<T> {
        let out = self.record(record)?;
        self.synchronize()?;
        Ok(out)
    }

    /// [`kit::Device::begin_capture`], dropping cached quantizations, which a replay would find stale.
    pub fn begin_capture(&self) -> Result<()> {
        self.device.begin_capture()?;
        self.clear_quantized();
        Ok(())
    }

    /// [`kit::Device::end_capture`]: what the capture computed is not what the quantization cache would describe
    /// after a replay, so it is dropped.
    pub fn end_capture(&self) -> Result<kit::Capture> {
        let capture = self.device.end_capture();
        self.clear_quantized();
        capture
    }

    /// [`kit::Device::discard_capture`], with the quantizations it cached.
    pub fn discard_capture(&self) {
        self.device.discard_capture();
        if let Ok(mut quantized) = self.quantized.lock() {
            quantized.clear();
        }
    }

    fn clear_quantized(&self) {
        self.quantized
            .lock()
            .expect("quantized cache poisoned")
            .clear();
    }

    /// Whether prompt attention over caches of `shape` runs on the cm2 matrix cores (an f16 cache's, or a quantized
    /// one's).
    pub fn prompt_attention_cm2(&self, shape: crate::CacheShape) -> bool {
        self.coop
            .as_ref()
            .is_some_and(|coop| coop.paged_prefill_cm2(shape, false).is_some())
    }

    /// Whether contiguous-KV prompt attention runs on the cm2 matrix cores for `head_size`.
    pub fn takes_flash_prompt_cm2(&self, head_size: usize) -> bool {
        self.coop
            .as_ref()
            .is_some_and(|coop| coop.flash_prompt_cm2(head_size, false, None).is_some())
    }

    /// Whether QSA's gathered rows run on the matrix cores ([`crate::QsaRowsAttention`]) over caches of `shape`.
    pub fn takes_qsa_rows(&self, shape: crate::CacheShape) -> bool {
        self.coop
            .as_ref()
            .is_some_and(|coop| coop.qsa_rows_cm2(shape).is_some())
    }

    pub fn has_matrix_cores(&self) -> bool {
        self.coop.is_some()
    }

    // the matrix-core kernels where the prompt matmuls take them
    pub(crate) fn matmul_coop(&self) -> Option<&CoopKernels> {
        self.coop.as_deref().filter(|_| self.coop_matmuls)
    }

    /// The cached int8 blocks of `values` floats of `x` from `x_off` (with their residuals' where `residual`), if
    /// nothing has written either since.
    pub(crate) fn find_quantized(
        &self,
        x: &Arc<crate::Buffer>,
        x_off: usize,
        values: usize,
        residual: bool,
    ) -> Option<(Arc<crate::Buffer>, usize)> {
        let cache = self.quantized.lock().expect("quantized cache poisoned");
        cache
            .iter()
            .find(|q| {
                Arc::ptr_eq(&q.x, x)
                    && q.x_off == x_off
                    && q.values == values
                    && q.residual == residual
                    && q.fragment_cols == 0
            })
            .map(|q| (q.blocks.clone(), q.s_off))
    }

    pub(crate) fn find_quantized_fragments(
        &self,
        x: &Arc<crate::Buffer>,
        x_off: usize,
        values: usize,
        cols: usize,
    ) -> Option<Arc<crate::Buffer>> {
        let cache = self.quantized.lock().expect("quantized cache poisoned");
        cache
            .iter()
            .find(|q| {
                Arc::ptr_eq(&q.x, x)
                    && q.x_off == x_off
                    && q.values == values
                    && q.fragment_cols == cols
            })
            .map(|q| q.blocks.clone())
    }

    pub(crate) fn remember_quantized(
        &self,
        x: &Arc<crate::Buffer>,
        x_off: usize,
        values: usize,
        blocks: &Arc<crate::Buffer>,
        s_off: usize,
        residual: bool,
    ) {
        let mut cache = self.quantized.lock().expect("quantized cache poisoned");
        if cache.len() >= QUANTIZED_KEPT {
            cache.remove(0);
        }
        cache.push(Quantized {
            x: x.clone(),
            x_off,
            values,
            blocks: blocks.clone(),
            s_off,
            residual,
            fragment_cols: 0,
        });
    }

    pub(crate) fn remember_quantized_fragments(
        &self,
        x: &Arc<crate::Buffer>,
        x_off: usize,
        values: usize,
        cols: usize,
        blocks: &Arc<crate::Buffer>,
    ) {
        let mut cache = self.quantized.lock().expect("quantized cache poisoned");
        if cache.len() >= QUANTIZED_KEPT {
            cache.remove(0);
        }
        cache.push(Quantized {
            x: x.clone(),
            x_off,
            values,
            blocks: blocks.clone(),
            s_off: 0,
            residual: false,
            fragment_cols: cols,
        });
    }
}

// drops cached quantizations that `buffer` holds the floats or the blocks of: something is about to write it
fn forget(cache: &QuantizedCache, buffer: vk::Buffer) {
    let mut cache = cache.lock().expect("quantized cache poisoned");
    if !cache.is_empty() {
        cache.retain(|q| q.x.buffer != buffer && q.blocks.buffer != buffer);
    }
}

impl Drop for Context {
    // the write hook holds the cache, and the cache buffers on the device: emptied, the device can go
    fn drop(&mut self) {
        self.clear_quantized();
    }
}

impl Recorder<'_> {
    /// This stream's per-block counters for fused matvecs ([`BLOCK_COUNTERS`] u32s), zeroed when first made.
    pub(crate) fn block_counters(&self) -> Result<vk::Buffer> {
        let mut counters = self.context.block_counters[self.stream()]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let counters = match &*counters {
            Some(counters) => counters.clone(),
            None => {
                let bytes = BLOCK_COUNTERS * 4;
                let made = Arc::new(crate::Buffer::new(self.context.device(), bytes)?);
                self.fill(made.buffer, bytes as u64, 0);
                counters.insert(made).clone()
            }
        };
        let buffer = counters.buffer;
        self.retain(counters);
        Ok(buffer)
    }
}

#[cfg(test)]
mod pipeline_statistics {
    use super::*;

    const SHADER_ENV: &str = "INFERENCE_VULKAN_STATS_SHADER";
    // every pipeline the context builds, a line each
    const ALL_SHADERS: &str = "all";
    const SHARED_STAT: &str = "Shared Memory Size";
    const REGISTER_STAT: &str = "Register Count";

    // the driver's statistics for the context's pipelines as it builds them (specialization constants, required
    // subgroup size, matrix-core features on), under kit::STATISTICS_ENV: one by name (INFERENCE_VULKAN_STATS_SHADER,
    // all its executables' statistics), or "all", each pipeline's registers and shared memory, most registers first
    #[test]
    #[ignore = "diagnostic"]
    fn print_pipeline_statistics() -> Result<()> {
        let Some(shader) = std::env::var(SHADER_ENV).ok() else {
            eprintln!("skipping: {SHADER_ENV} unset");
            return Ok(());
        };
        if std::env::var_os(kit::STATISTICS_ENV).is_none() {
            eprintln!(
                "skipping: set {} so the context's builds capture statistics",
                kit::STATISTICS_ENV
            );
            return Ok(());
        }
        let context = Context::open(0, MatrixCores::Any)?;
        let pipelines: Vec<&kit::Pipeline> = context
            .kernels
            .all()
            .chain(context.coop.iter().flat_map(|coop| coop.all()))
            .chain(context.encoders.all(context.device())?)
            .collect();
        if shader == ALL_SHADERS {
            let mut rows: Vec<_> = pipelines
                .iter()
                .map(|p| {
                    let first = p.statistics().and_then(|e| e.first());
                    let stat = |name| first.and_then(|e| e.number(name));
                    (p.name(), stat(REGISTER_STAT), stat(SHARED_STAT))
                })
                .collect();
            rows.sort_by_key(|row| std::cmp::Reverse(row.1));
            let shown = |n: Option<u64>| n.map_or("-".into(), |n| n.to_string());
            for (name, registers, shared) in rows {
                println!(
                    "{name:<40} registers {:>4}  shared {:>6}",
                    shown(registers),
                    shown(shared)
                );
            }
            return Ok(());
        }
        let Some(pipeline) = pipelines.iter().find(|p| p.name() == shader) else {
            println!("no pipeline named {shader}");
            return Ok(());
        };
        for executable in pipeline.statistics().unwrap_or_default() {
            println!(
                "{:?} (subgroup {})",
                executable.name, executable.subgroup_size
            );
            for stat in &executable.statistics {
                println!("  {:?}: {}", stat.name, stat.value);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // recordings read the unit's limits and cannot probe them, so a context has them from the start
    #[test]
    fn a_context_knows_its_units_limits() -> Result<()> {
        let context = match Context::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let device = context.device();
        assert_eq!(
            device.known_unit_limits().is_some(),
            device.compute_units().is_some()
        );
        Ok(())
    }
}

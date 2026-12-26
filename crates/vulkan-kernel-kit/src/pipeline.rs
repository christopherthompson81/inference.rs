use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk;

use crate::{Device, Error, Recorder, Result};

/// A compute pipeline over `bindings` storage buffers (bindings 0..n of set 0, pushed per dispatch) and a block of
/// push constants.
pub struct Pipeline {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    bindings: usize,
    push_bytes: u32,
    name: &'static str,
    // bit b: binding b's buffer may be written (its block not decorated NonWritable)
    writes: u64,
    unit: crate::Unit,
    // precomputed from SPIR-V workgroup size and driver statistics once at build time
    pub(crate) footprint: crate::Footprint,
    // whether the spec asked for statistics via `PipelineSpec::resident()` (so profiling cannot alter `workgroups_a_unit`)
    #[cfg(feature = "residency")]
    pub(crate) resident_requested: bool,
    // cached `workgroups_a_unit` result so hot-path callers avoid per-dispatch lookups
    #[cfg(feature = "residency")]
    pub(crate) resident_groups: std::sync::OnceLock<Option<u32>>,
    // the driver's statistics, under STATISTICS_ENV or `PipelineSpec::resident()`
    statistics: Option<std::sync::Arc<[crate::Executable]>>,
    // what it was built from, for a recording to rebuild it
    #[cfg(feature = "bench")]
    pub(crate) spec: PipelineSpec,
}

// VkPipelineCacheHeaderVersionOne: header length, version, vendor, device (u32 each), then the cache UUID
const CACHE_HEADER_BYTES: usize = 16 + vk::UUID_SIZE;
// a cache file past this is not loaded, so the next run writes back only the pipelines it built: a driver keeps every
// entry it loads, and each shader edit or bench variant adds one no later build reads (a 3090's full set is ~35 MB; a
// dev cache had grown to 171 MB, 0.2 s more each process to read)
const MAX_CACHE_BYTES: usize = 256 << 20;
// past this a pruning process starts over: what it writes, a full set at most more, stays loadable for those after it
const PRUNE_CACHE_BYTES: usize = MAX_CACHE_BYTES / 2;

/// Set, [`PipelineCache::open`] starts from nothing where the cache file is past half its cap, so the file it writes
/// holds only what it built: for a run's first process (a test suite's warm-up), not for processes that open it at once.
pub const PRUNE_CACHE_ENV: &str = "VULKAN_KIT_PRUNE_PIPELINE_CACHE";

#[cfg(feature = "bench")]
thread_local! {
    // a diagnosis's cap on each dispatch's workgroups on this thread, and the most a dispatch asked for under it
    static GRID_CAP: std::cell::Cell<(Option<u64>, u64)> = const { std::cell::Cell::new((None, 0)) };
}

/// Runs `f` with every dispatch this thread records cut to at most `cap` workgroups (x first, then y, then z), and
/// returns its result with the most workgroups a dispatch asked for. Timing only: the cut dispatches' results are wrong.
#[cfg(feature = "bench")]
pub(crate) fn with_grid_cap<T>(cap: Option<u64>, f: impl FnOnce() -> T) -> (T, u64) {
    let previous = GRID_CAP.with(|c| c.replace((cap, 0)));
    let out = f();
    let (_, asked) = GRID_CAP.with(|c| c.replace(previous));
    (out, asked)
}

#[cfg(feature = "bench")]
fn capped(groups: [u32; 3]) -> [u32; 3] {
    GRID_CAP.with(|c| {
        let (cap, asked) = c.get();
        let total = groups.iter().map(|&g| u64::from(g)).product::<u64>();
        c.set((cap, asked.max(total)));
        let Some(cap) = cap else { return groups };
        let mut left = cap.max(1);
        groups.map(|g| {
            let kept = u64::from(g).min(left).max(1);
            left = (left / kept).max(1);
            kept as u32
        })
    })
}

// SPIR-V opcodes and decorations the binding scan reads
const OP_TYPE_POINTER: u32 = 32;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const DECORATION_NON_WRITABLE: u32 = 24;
const DECORATION_BINDING: u32 = 33;
const DECORATION_SPEC_ID: u32 = 1;

// whether the module declares specialization constant `id`: NVIDIA's pipeline cache keeps no pipeline whose
// specialization names an id the module lacks, so each such build compiles again
fn declares_constant(code: &[u32], id: u32) -> bool {
    let mut at = 5;
    while at < code.len() {
        let count = (code[at] >> 16) as usize;
        let w = &code[at..(at + count.max(1)).min(code.len())];
        if code[at] & 0xffff == OP_DECORATE
            && w.len() >= 4
            && w[2] == DECORATION_SPEC_ID
            && w[3] == id
        {
            return true;
        }
        at += count.max(1);
    }
    false
}

// which bindings a module may write: a binding's variables, each writable unless it or every member of its block is
// NonWritable
fn writable_bindings(code: &[u32]) -> u64 {
    use std::collections::{HashMap, HashSet};
    let mut binding = HashMap::new();
    let mut readonly_vars = HashSet::new();
    // block -> (members, NonWritable members)
    let mut members: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut pointee = HashMap::new();
    let mut var_type = HashMap::new();
    let mut at = 5;
    while at < code.len() {
        let count = (code[at] >> 16) as usize;
        let op = code[at] & 0xffff;
        let w = &code[at..(at + count.max(1)).min(code.len())];
        match op {
            OP_DECORATE if w.len() >= 3 => match w[2] {
                DECORATION_BINDING if w.len() >= 4 => {
                    binding.insert(w[1], w[3]);
                }
                DECORATION_NON_WRITABLE => {
                    readonly_vars.insert(w[1]);
                }
                _ => {}
            },
            OP_MEMBER_DECORATE if w.len() >= 4 => {
                let entry = members.entry(w[1]).or_default();
                entry.0 = entry.0.max(w[2] + 1);
                if w[3] == DECORATION_NON_WRITABLE {
                    entry.1 += 1;
                }
            }
            OP_TYPE_POINTER if w.len() >= 4 => {
                pointee.insert(w[1], w[3]);
            }
            OP_VARIABLE if w.len() >= 3 => {
                var_type.insert(w[2], w[1]);
            }
            _ => {}
        }
        at += count.max(1);
    }
    let mut writes = 0u64;
    for (var, &b) in &binding {
        let block = var_type.get(var).and_then(|t| pointee.get(t));
        // Offset decorates every member of a block, so its count is the block's members
        let readonly = readonly_vars.contains(var)
            || block
                .and_then(|s| members.get(s))
                .is_some_and(|&(n, ro)| n > 0 && ro >= n);
        if !readonly && b < 64 {
            writes |= 1 << b;
        }
    }
    writes
}

/// A pipeline cache read from and written back to the user's cache directory ([`crate::Options::pipeline_cache_dir`],
/// a file per device and driver build), so pipelines compiled by an earlier run skip the driver's compile.
pub struct PipelineCache {
    cache: vk::PipelineCache,
    path: Option<PathBuf>,
    loaded: usize,
}

pub(crate) fn user_cache() -> Option<PathBuf> {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
}

// whether to load `data`: a cache this device and driver wrote (drivers need not check a foreign one), under the cap
fn loadable(data: &[u8], properties: &vk::PhysicalDeviceProperties) -> bool {
    let word = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().expect("4 bytes"));
    data.len() >= CACHE_HEADER_BYTES
        && data.len() <= MAX_CACHE_BYTES
        && word(0) as usize >= CACHE_HEADER_BYTES
        && word(4) == vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32
        && word(8) == properties.vendor_id
        && word(12) == properties.device_id
        && data[16..CACHE_HEADER_BYTES] == properties.pipeline_cache_uuid
}

impl PipelineCache {
    pub fn open(device: &Device) -> Result<Self> {
        let properties = device.properties();
        let uuid: String = properties
            .pipeline_cache_uuid
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let path =
            Option::zip(user_cache(), device.pipeline_cache_dir.as_ref()).map(|(dir, sub)| {
                dir.join(sub).join(format!(
                    "{:04x}-{:04x}-{uuid}.bin",
                    properties.vendor_id, properties.device_id
                ))
            });
        let data = path
            .as_ref()
            .and_then(|path| std::fs::read(path).ok())
            .filter(|data| loadable(data, properties))
            .filter(|data| {
                data.len() <= PRUNE_CACHE_BYTES || std::env::var_os(PRUNE_CACHE_ENV).is_none()
            })
            .unwrap_or_default();
        // SAFETY: the create info and its data outlive the call
        let cache = unsafe {
            device.raw().create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(&data),
                None,
            )?
        };
        Ok(Self {
            cache,
            path,
            loaded: data.len(),
        })
    }

    /// Every spec's pipeline, in order, built across the machine's cores: the driver compiles each one on the calling
    /// thread.
    pub fn build_all(&self, device: &Device, specs: &[PipelineSpec]) -> Result<Vec<Pipeline>> {
        Pipeline::build_all(
            device.raw(),
            device.executable_properties.as_ref(),
            device.features().statistics,
            device.pack_half_rounds_even(),
            device.features().fused_fma,
            self.cache,
            specs,
        )
    }

    /// Writes the cache back where it grew (best effort: a read-only cache only costs the next run its compile),
    /// then destroys it.
    pub fn finish(self, device: &Device) {
        let device = device.raw();
        // SAFETY: `self` is gone after this, so no pipeline creation still uses the cache
        let data = unsafe { device.get_pipeline_cache_data(self.cache) }.unwrap_or_default();
        if let Some(path) = &self.path
            && data.len() != self.loaded
            && let Some(dir) = path.parent()
            && std::fs::create_dir_all(dir).is_ok()
        {
            // a temporary beside it, renamed into place, so another process never reads half a file
            let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
            if std::fs::write(&temporary, &data).is_ok()
                && std::fs::rename(&temporary, path).is_err()
            {
                let _ = std::fs::remove_file(&temporary);
            }
        }
        // SAFETY: as above
        unsafe { device.destroy_pipeline_cache(self.cache, None) };
    }
}

/// Caps the threads [`PipelineCache::build_all`] compiles on (default: every core), for test runs whose processes
/// each build at once.
pub const BUILD_THREADS_ENV: &str = "VULKAN_KIT_BUILD_THREADS";

/// The specialization constant id every pipeline sets to [`Device::pack_half_rounds_even`] (1 or 0), for a shader that
/// narrows to f16 through `packHalf2x16` where it rounds and by hand elsewhere.
pub const PACK_HALF_RTE_CONSTANT: u32 = 100;

/// What [`PipelineCache::build_all`] builds one pipeline from.
#[derive(Clone, Copy)]
pub struct PipelineSpec {
    pub(crate) spirv: &'static [u8],
    pub(crate) bindings: usize,
    pub(crate) push_bytes: u32,
    pub(crate) name: &'static str,
    pub(crate) subgroup: Option<u32>,
    // the shader's specialization constant 0, where it is given
    constant: Option<u32>,
    // its specialization constants 0, 1, ... in order, where given (over `constant`)
    constants: &'static [u32],
    // the driver's statistics captured whatever STATISTICS_ENV says, for its workgroups a compute unit
    resident: bool,
    // its f32 `fma`s round once where the device can
    fused_fma: bool,
}

impl PipelineSpec {
    // its specialization constants as a slice, in order
    #[cfg(feature = "bench")]
    pub(crate) fn value_slice(&self) -> &[u32] {
        match &self.constant {
            Some(c) if self.constants.is_empty() => std::slice::from_ref(c),
            _ => self.constants,
        }
    }

    // the Vulkan version its SPIR-V was built for: past 1.5 (what a 1.2 target writes), 1.3
    #[cfg(feature = "bench")]
    pub(crate) fn target(&self) -> crate::Target {
        const SPIRV_1_5: u32 = 0x0001_0500;
        let version = self
            .spirv
            .get(4..8)
            .map_or(0, |w| u32::from_le_bytes(w.try_into().expect("four bytes")));
        if version > SPIRV_1_5 {
            crate::Target::Vulkan13
        } else {
            crate::Target::Vulkan12
        }
    }

    // its specialization constants' values, in order
    pub(crate) fn values(&self) -> Vec<u32> {
        if self.constants.is_empty() {
            self.constant.into_iter().collect()
        } else {
            self.constants.to_vec()
        }
    }

    /// A compute shader's SPIR-V, the storage buffers it binds, its push constants' size, and the name profiles and
    /// debug labels give it.
    pub const fn new(
        spirv: &'static [u8],
        bindings: usize,
        push_bytes: u32,
        name: &'static str,
    ) -> Self {
        Self {
            spirv,
            bindings,
            push_bytes,
            name,
            subgroup: None,
            constant: None,
            constants: &[],
            resident: false,
            fused_fma: false,
        }
    }

    /// With the driver's statistics captured where the device reports them, for `Pipeline::workgroups_a_unit`.
    pub const fn resident(self) -> Self {
        Self {
            resident: true,
            ..self
        }
    }

    /// With each f32 `fma` rounding once where the device has [`crate::Features::fused_fma`], for error-free arithmetic. A
    /// driver may split a plain one, which is faster where rounding does not matter (780M prompt matmuls, 2 to 10%).
    pub const fn fused_fma(self) -> Self {
        Self {
            fused_fma: true,
            ..self
        }
    }

    // the same pipeline over other SPIR-V: a candidate build replayed in its place
    #[cfg(feature = "bench")]
    pub(crate) fn with_spirv(self, spirv: &'static [u8]) -> Self {
        Self { spirv, ..self }
    }

    /// With its specialization constants 0, 1, ... set to `values` in order.
    pub const fn constants(self, values: &'static [u32]) -> Self {
        Self {
            constants: values,
            ..self
        }
    }

    /// With its specialization constant 0 set to `value`.
    pub const fn constant(self, value: u32) -> Self {
        Self {
            constant: Some(value),
            ..self
        }
    }

    /// With its subgroups `subgroup` invocations wide where given (VK_EXT_subgroup_size_control).
    pub const fn subgroup(self, subgroup: Option<u32>) -> Self {
        Self { subgroup, ..self }
    }
}

impl Pipeline {
    // every spec's pipeline, in order, built across the machine's cores through `cache`
    fn build_all(
        device: &ash::Device,
        props: Option<&ash::khr::pipeline_executable_properties::Device>,
        every: bool,
        pack_half_rte: bool,
        fused_fma: bool,
        cache: vk::PipelineCache,
        specs: &[PipelineSpec],
    ) -> Result<Vec<Self>> {
        let next = AtomicUsize::new(0);
        let cap = std::env::var(BUILD_THREADS_ENV)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0);
        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(cap.unwrap_or(usize::MAX))
            .min(specs.len());
        let mut built: Vec<(usize, Result<Self>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let mut out = Vec::new();
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(spec) = specs.get(index) else {
                                break out;
                            };
                            // statistics for every pipeline under STATISTICS_ENV, else for those that ask
                            let props = props.filter(|_| every || spec.resident);
                            out.push((
                                index,
                                Self::build(device, props, pack_half_rte, fused_fma, cache, spec),
                            ));
                        }
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                })
                .collect()
        });
        built.sort_by_key(|(index, _)| *index);
        built.into_iter().map(|(_, pipeline)| pipeline).collect()
    }

    // its subgroups `subgroup` invocations wide when given (VK_EXT_subgroup_size_control); vkCreateComputePipelines
    // synchronizes the cache itself
    fn build(
        device: &ash::Device,
        props: Option<&ash::khr::pipeline_executable_properties::Device>,
        pack_half_rte: bool,
        fused_fma: bool,
        cache: vk::PipelineCache,
        spec: &PipelineSpec,
    ) -> Result<Self> {
        let PipelineSpec {
            spirv,
            bindings,
            push_bytes,
            name,
            subgroup,
            ..
        } = *spec;
        let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv))
            .map_err(|err| Error::Invalid(format!("embedded SPIR-V: {err}")))?;
        let code = if fused_fma && spec.fused_fma {
            crate::fma::fuse(code)
        } else {
            code
        };
        let writes = writable_bindings(&code);
        let unit = crate::Unit::of_spirv(&code);
        let values = spec.values();
        let threads = crate::units::workgroup_threads(&code, &values);
        let layout_bindings: Vec<_> = (0..bindings as u32)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(push_bytes)];
        // SAFETY: each create info and what it points to outlives its call; the module is only needed until the
        // pipeline exists
        unsafe {
            let set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&layout_bindings),
                None,
            )?;
            let set_layouts = [set_layout];
            let layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push),
                None,
            )?;
            let module = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(subgroup.unwrap_or_default());
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            if subgroup.is_some() {
                stage = stage.push_next(&mut required);
            }
            // the spec's constants, then the device's the module declares
            let device_constants: Vec<_> =
                [(crate::PACK_HALF_RTE_CONSTANT, u32::from(pack_half_rte))]
                    .into_iter()
                    .filter(|&(id, _)| declares_constant(&code, id))
                    .collect();
            let entries: Vec<_> = (0..values.len() as u32)
                .map(|id| (id, 4 * id))
                .chain(
                    (0..device_constants.len())
                        .map(|i| (device_constants[i].0, 4 * (values.len() + i) as u32)),
                )
                .map(|(id, offset)| {
                    vk::SpecializationMapEntry::default()
                        .constant_id(id)
                        .offset(offset)
                        .size(4)
                })
                .collect();
            let data: Vec<u8> = values
                .iter()
                .copied()
                .chain(device_constants.iter().map(|c| c.1))
                .flat_map(|v| v.to_ne_bytes())
                .collect();
            let specialization = vk::SpecializationInfo::default()
                .map_entries(&entries)
                .data(&data);
            if !entries.is_empty() {
                stage = stage.specialization_info(&specialization);
            }
            let created = device.create_compute_pipelines(
                cache,
                &[vk::ComputePipelineCreateInfo::default()
                    .flags(if props.is_some() {
                        vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR
                    } else {
                        vk::PipelineCreateFlags::empty()
                    })
                    .stage(stage)
                    .layout(layout)],
                None,
            );
            device.destroy_shader_module(module, None);
            let pipeline = created.map_err(|(_, err)| err)?[0];
            crate::count::note_built(name);
            // a driver that will not report them leaves the pipeline without
            let statistics: Option<std::sync::Arc<[crate::Executable]>> = props
                .and_then(|props| crate::stats::executables(props, pipeline).ok())
                .map(Into::into);
            let footprint = {
                let executable = statistics.as_deref().and_then(|e| e.first());
                let number = |stat: &str| {
                    executable
                        .and_then(|e| e.number(stat))
                        .and_then(|n| u32::try_from(n).ok())
                };
                crate::Footprint {
                    threads,
                    registers: number("Register Count"),
                    // NVIDIA's name, then RADV's
                    shared: number("Shared Memory Size").or_else(|| number("LDS size")),
                }
            };
            Ok(Self {
                set_layout,
                layout,
                pipeline,
                bindings,
                push_bytes,
                name,
                writes,
                unit,
                footprint,
                #[cfg(feature = "residency")]
                resident_requested: spec.resident,
                #[cfg(feature = "residency")]
                resident_groups: std::sync::OnceLock::new(),
                statistics,
                #[cfg(feature = "bench")]
                spec: *spec,
            })
        }
    }

    /// Records one dispatch over `groups` workgroups with `buffers` bound in order and `push` as its constants, ordered
    /// before whatever recorded after it reads what it writes or writes what it touches.
    pub fn dispatch(
        &self,
        recorder: &Recorder<'_>,
        buffers: &[vk::Buffer],
        push: &[u8],
        groups: [u32; 3],
    ) {
        self.record(recorder, buffers, push, groups, true);
    }

    /// As [`Self::dispatch`], but free to run alongside the next dispatch, which must neither read what this one
    /// writes nor write what it reads.
    pub fn dispatch_beside_next(
        &self,
        recorder: &Recorder<'_>,
        buffers: &[vk::Buffer],
        push: &[u8],
        groups: [u32; 3],
    ) {
        self.record(recorder, buffers, push, groups, false);
    }

    fn record(
        &self,
        recorder: &Recorder<'_>,
        buffers: &[vk::Buffer],
        push: &[u8],
        groups: [u32; 3],
        ordered: bool,
    ) {
        assert_eq!(
            buffers.len(),
            self.bindings,
            "a dispatch binds every buffer its pipeline takes"
        );
        assert_eq!(
            push.len(),
            self.push_bytes as usize,
            "a dispatch pushes its pipeline's constants whole"
        );
        let prepare = crate::stream::time(crate::stream::HostPhase::Prepare);
        let infos: Vec<_> = buffers
            .iter()
            .map(|&buffer| {
                vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .range(vk::WHOLE_SIZE)
            })
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        let context = recorder.context;
        for (b, &buffer) in buffers.iter().enumerate() {
            let write = self.writes & (1 << b) != 0;
            if write {
                context.written(buffer);
            }
            crate::stream::note_access(buffer, write);
        }
        let label = context.labels.as_ref().map(|labels| {
            (
                labels,
                std::ffi::CString::new(self.name).unwrap_or_default(),
            )
        });
        drop(prepare);
        let hazards = crate::stream::time(crate::stream::HostPhase::Hazards);
        recorder.order_dispatch(buffers, self.writes, !ordered);
        drop(hazards);
        crate::count::note_dispatch(self.name);
        #[cfg(feature = "bench")]
        crate::record::note(recorder, self, buffers, push, groups);
        #[cfg(feature = "bench")]
        let groups = capped(groups);
        let _commands = crate::stream::time(crate::stream::HostPhase::Commands);
        // SAFETY: the command buffer is recording, and the descriptors' buffers outlive the submit (its caller waits)
        unsafe {
            if let Some((labels, name)) = &label {
                labels.cmd_begin_debug_utils_label(
                    recorder.buffer,
                    &vk::DebugUtilsLabelEXT::default().label_name(name),
                );
            }
            let t = crate::stream::time(crate::stream::HostPhase::Bind);
            context.device.cmd_bind_pipeline(
                recorder.buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline,
            );
            drop(t);
            let t = crate::stream::time(crate::stream::HostPhase::Descriptors);
            context.push_descriptor.cmd_push_descriptor_set(
                recorder.buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &writes,
            );
            drop(t);
            let t = crate::stream::time(crate::stream::HostPhase::Constants);
            context.device.cmd_push_constants(
                recorder.buffer,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push,
            );
            drop(t);
            let t = crate::stream::time(crate::stream::HostPhase::Dispatch);
            context
                .device
                .cmd_dispatch(recorder.buffer, groups[0], groups[1], groups[2]);
            drop(t);
            if let Some((labels, _)) = &label {
                labels.cmd_end_debug_utils_label(recorder.buffer);
            }
        }
        recorder.dispatches.set(recorder.dispatches.get() + 1);
        if let Some(statistics) = &self.statistics {
            let mut seen = recorder.pipelines.borrow_mut();
            if !seen
                .iter()
                .any(|(_, s)| std::sync::Arc::ptr_eq(s, statistics))
            {
                seen.push((self.name, statistics.clone()));
            }
        }
        if let Some(units) = recorder.units.borrow_mut().as_mut()
            && !units.iter().any(|&(name, _)| name == self.name)
        {
            units.push((self.name, self.unit));
        }
        crate::stream::count_phase_dispatch();
        recorder.profile(
            self.name,
            self.unit,
            groups.iter().map(|&g| u64::from(g)).product(),
            self.footprint(),
        );
    }

    /// The driver's statistics for what it compiled, where [`crate::STATISTICS_ENV`] asked for them.
    pub fn statistics(&self) -> Option<&[crate::Executable]> {
        self.statistics.as_deref()
    }

    /// The name it was built with.
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// What its multiply-adds run on, from its SPIR-V.
    pub fn unit(&self) -> crate::Unit {
        self.unit
    }

    /// What its workgroup holds on a compute unit: registers and shared memory only where the driver's statistics
    /// were captured ([`crate::STATISTICS_ENV`], [`PipelineSpec::resident`], or while profiling).
    pub fn footprint(&self) -> crate::Footprint {
        self.footprint
    }

    /// The bindings its shader may write, bit `b` for binding `b`.
    pub fn writes(&self) -> u64 {
        self.writes
    }

    /// # Safety
    /// No submit may still use the pipeline, and it must not be dispatched after.
    pub unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: the caller's contract
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

#[cfg(test)]
mod cache_tests {
    use super::{CACHE_HEADER_BYTES, MAX_CACHE_BYTES, loadable};
    use ash::vk;

    // a cache this device's driver wrote loads up to the cap; past it, or another device's, it does not
    #[test]
    fn a_cache_loads_when_it_is_this_devices_and_under_the_cap() {
        let properties = vk::PhysicalDeviceProperties {
            vendor_id: 0x10de,
            device_id: 0x2204,
            pipeline_cache_uuid: [7; vk::UUID_SIZE],
            ..Default::default()
        };
        let mut data = Vec::new();
        for word in [
            CACHE_HEADER_BYTES as u32,
            vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32,
            properties.vendor_id,
            properties.device_id,
        ] {
            data.extend(word.to_le_bytes());
        }
        data.extend(properties.pipeline_cache_uuid);
        assert!(loadable(&data, &properties));
        data.resize(MAX_CACHE_BYTES, 0);
        assert!(loadable(&data, &properties));
        data.push(0);
        assert!(!loadable(&data, &properties));
        data.truncate(CACHE_HEADER_BYTES);
        let other = vk::PhysicalDeviceProperties {
            device_id: 0x2208,
            ..properties
        };
        assert!(!loadable(&data, &other));
    }
}

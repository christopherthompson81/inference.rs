use std::ffi::CStr;

use ash::vk;

use crate::device::{eligible, open_instance};
use crate::{Error, Result};

// a layout wider than any shader's: unused bindings and push bytes are allowed
const BINDINGS: u32 = 16;
const PUSH_BYTES: u32 = 128;

/// One statistic a driver reports for a compiled pipeline (VK_KHR_pipeline_executable_properties).
#[derive(Clone, Debug)]
pub struct Statistic {
    pub name: String,
    pub value: String,
    /// The value, where it is an integer.
    pub number: Option<u64>,
}

/// One executable the driver compiled a pipeline into, with its statistics: registers, spills, shared memory and the
/// like, under the driver's own names.
#[derive(Clone, Debug)]
pub struct Executable {
    pub name: String,
    pub subgroup_size: u32,
    pub statistics: Vec<Statistic>,
}

// NVIDIA's "Local Memory Size" carries this bit above the bytes (seen on the 3090 for every pipeline)
const NVIDIA_LOCAL_MEMORY_FLAG: u64 = 1 << 36;

impl Executable {
    /// Its statistics in one line: registers, local (spilled) and shared memory where the driver names them, else every
    /// numeric statistic.
    pub fn summary(&self) -> String {
        let local = self
            .number("Local Memory Size")
            .map(|bytes| bytes & !NVIDIA_LOCAL_MEMORY_FLAG);
        match (
            self.number("Register Count"),
            local,
            self.number("Shared Memory Size"),
        ) {
            (Some(registers), Some(local), Some(shared)) => {
                format!("{registers} registers, {local} B local, {shared} B shared")
            }
            _ => self
                .statistics
                .iter()
                .filter(|stat| stat.number.is_some())
                .map(|stat| format!("{} {}", stat.name, stat.value))
                .collect::<Vec<_>>()
                .join(", "),
        }
    }

    /// The statistic named `name`, as a number.
    pub fn number(&self, name: &str) -> Option<u64> {
        self.statistics
            .iter()
            .find(|stat| stat.name == name)
            .and_then(|stat| stat.number)
    }
}

/// What [`pipeline_statistics`] found on the first device.
#[derive(Debug)]
pub struct StatisticsReport {
    pub device_name: String,
    pub max_shared_memory: u64,
    /// Each shader's executables, or why the driver would not build it.
    pub pipelines: Vec<(String, std::result::Result<Vec<Executable>, vk::Result>)>,
}

// a statistic's value as text, and as a number where it is one
fn stat_value(stat: &vk::PipelineExecutableStatisticKHR<'_>) -> (String, Option<u64>) {
    // SAFETY: the format names the union's member
    unsafe {
        match stat.format {
            vk::PipelineExecutableStatisticFormatKHR::BOOL32 => (stat.value.b32.to_string(), None),
            vk::PipelineExecutableStatisticFormatKHR::INT64 => (
                stat.value.i64.to_string(),
                u64::try_from(stat.value.i64).ok(),
            ),
            vk::PipelineExecutableStatisticFormatKHR::UINT64 => {
                (stat.value.u64.to_string(), Some(stat.value.u64))
            }
            _ => (stat.value.f64.to_string(), None),
        }
    }
}

fn text(name: std::result::Result<&CStr, std::ffi::FromBytesUntilNulError>) -> String {
    name.map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The driver's statistics for each compute shader in `shaders` (a name and its SPIR-V), built on the first device
/// on a device of its own with statistics capture on; `None` without a device.
pub fn pipeline_statistics(shaders: &[(String, Vec<u8>)]) -> Result<Option<StatisticsReport>> {
    let (_entry, instance) = open_instance(false)?;
    let found = eligible(&instance).map(|found| found.into_iter().next());
    let Some(eligible) = found.inspect_err(|_| {
        // SAFETY: nothing was created from the instance
        unsafe { instance.destroy_instance(None) }
    })?
    else {
        // SAFETY: as above
        unsafe { instance.destroy_instance(None) };
        return Ok(None);
    };
    // SAFETY: `physical` came from this instance
    let properties = unsafe { instance.get_physical_device_properties(eligible.physical) };
    let priorities = [1.0];
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(eligible.family)
        .queue_priorities(&priorities)];
    let extensions = [ash::khr::pipeline_executable_properties::NAME.as_ptr()];
    let mut executable = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
        .pipeline_executable_info(true);
    let mut features11 =
        vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
        .shader_float16(true)
        .shader_int8(true)
        .vulkan_memory_model(true);
    let mut report = StatisticsReport {
        device_name: text(properties.device_name_as_c_str()),
        max_shared_memory: u64::from(properties.limits.max_compute_shared_memory_size),
        pipelines: Vec::with_capacity(shaders.len()),
    };
    // SAFETY: every create info and what it points to outlives its call; all objects die before the instance
    let built = unsafe {
        let device = instance.create_device(
            eligible.physical,
            &vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&extensions)
                .push_next(&mut executable)
                .push_next(&mut features11)
                .push_next(&mut features12),
            None,
        );
        let built = device.map_err(Error::from).and_then(|device| {
            let props = ash::khr::pipeline_executable_properties::Device::new(&instance, &device);
            let built = statistics(&device, &props, shaders, &mut report.pipelines);
            device.destroy_device(None);
            built
        });
        instance.destroy_instance(None);
        built
    };
    built.map(|()| Some(report))
}

// SAFETY: `device` and `props` are live and from one instance
unsafe fn statistics(
    device: &ash::Device,
    props: &ash::khr::pipeline_executable_properties::Device,
    shaders: &[(String, Vec<u8>)],
    out: &mut Vec<(String, std::result::Result<Vec<Executable>, vk::Result>)>,
) -> Result<()> {
    let bindings: Vec<_> = (0..BINDINGS)
        .map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    // SAFETY: the caller's contract; each create info outlives its call, and every object is destroyed here
    unsafe {
        let set_layout = device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
            None,
        )?;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(PUSH_BYTES)];
        let set_layouts = [set_layout];
        let layout = device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(&push),
            None,
        );
        let layout = match layout {
            Ok(layout) => layout,
            Err(err) => {
                device.destroy_descriptor_set_layout(set_layout, None);
                return Err(err.into());
            }
        };
        let mut result = Ok(());
        for (name, spirv) in shaders {
            match pipeline(device, props, layout, spirv) {
                Ok(executables) => out.push((name.clone(), executables)),
                Err(err) => {
                    result = Err(err);
                    break;
                }
            }
        }
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_set_layout(set_layout, None);
        result
    }
}

// one shader's executables, or the driver's refusal to build it
// SAFETY: as `statistics`, with `layout` from `device`
unsafe fn pipeline(
    device: &ash::Device,
    props: &ash::khr::pipeline_executable_properties::Device,
    layout: vk::PipelineLayout,
    spirv: &[u8],
) -> Result<std::result::Result<Vec<Executable>, vk::Result>> {
    let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv))
        .map_err(|err| Error::Invalid(format!("SPIR-V: {err}")))?;
    // SAFETY: the caller's contract; the module dies once the pipeline is made, the pipeline before returning
    unsafe {
        let module = device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
        let created = device.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR)
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(module)
                        .name(c"main"),
                )
                .layout(layout)],
            None,
        );
        device.destroy_shader_module(module, None);
        let pipeline = match created {
            Ok(pipelines) => pipelines[0],
            Err((_, err)) => return Ok(Err(err)),
        };
        let read = executables(props, pipeline);
        device.destroy_pipeline(pipeline, None);
        Ok(Ok(read?))
    }
}

/// The executables `pipeline` compiled into, with their statistics.
/// # Safety
/// `pipeline` is live, from the device `props` was made for, and was created with statistics capture on.
pub(crate) unsafe fn executables(
    props: &ash::khr::pipeline_executable_properties::Device,
    pipeline: vk::Pipeline,
) -> std::result::Result<Vec<Executable>, vk::Result> {
    let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
    // SAFETY: the caller's contract
    unsafe {
        props
            .get_pipeline_executable_properties(&info)?
            .iter()
            .enumerate()
            .map(|(index, executable)| {
                let which = vk::PipelineExecutableInfoKHR::default()
                    .pipeline(pipeline)
                    .executable_index(index as u32);
                let statistics = props
                    .get_pipeline_executable_statistics(&which)?
                    .iter()
                    .map(|stat| {
                        let (value, number) = stat_value(stat);
                        Statistic {
                            name: text(stat.name_as_c_str()),
                            value,
                            number,
                        }
                    })
                    .collect();
                Ok(Executable {
                    name: text(executable.name_as_c_str()),
                    subgroup_size: executable.subgroup_size,
                    statistics,
                })
            })
            .collect()
    }
}

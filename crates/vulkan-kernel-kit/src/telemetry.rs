use ash::vk;

use crate::Device;

const NVIDIA_VENDOR_ID: u32 = 0x10de;
const NVIDIA_SMI: &str = "nvidia-smi";
const QUERY: &str =
    "--query-gpu=clocks.sm,clocks.mem,clocks.max.mem,temperature.gpu,clocks_event_reasons.active";
// a memory clock below this share of its maximum right after work means the GPU had not left an idle state
const LOW_MEMORY_CLOCK: f64 = 0.9;
// clocks_event_reasons bits that slow the clocks under load: software power cap, hardware slowdown, software and
// hardware thermal slowdown, hardware power brake (idle, application clocks and display clocks are not)
const SLOWING_REASONS: [(u64, &str); 5] = [
    (0x4, "power cap"),
    (0x8, "hardware slowdown"),
    (0x20, "thermal"),
    (0x40, "hardware thermal"),
    (0x80, "power brake"),
];

/// A GPU's clocks, temperature and what slows them, at one moment.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuState {
    pub sm_mhz: u32,
    pub mem_mhz: u32,
    pub mem_max_mhz: u32,
    pub temp_c: f32,
    /// What held the clocks down when sampled (power cap, thermal); empty when nothing did.
    pub slowed_by: Vec<&'static str>,
}

impl GpuState {
    /// What makes a timing taken in this state untrustworthy: clocks held down, or memory clocked at an idle rate.
    pub fn problem(&self) -> Option<String> {
        if !self.slowed_by.is_empty() {
            return Some(format!("clocks held down by {}", self.slowed_by.join(", ")));
        }
        (f64::from(self.mem_mhz) < LOW_MEMORY_CLOCK * f64::from(self.mem_max_mhz)).then(|| {
            format!(
                "memory clocked at {} of {} MHz (an idle state)",
                self.mem_mhz, self.mem_max_mhz
            )
        })
    }
}

/// Reads a device's [`GpuState`] where the vendor offers a way: `nvidia-smi` for NVIDIA, by the device's PCI address.
pub struct Telemetry {
    pci: Option<String>,
}

impl Telemetry {
    pub fn new(device: &Device) -> Self {
        let pci = (device.properties().vendor_id == NVIDIA_VENDOR_ID)
            .then(|| pci_address(device))
            .flatten();
        Self { pci }
    }

    /// The device's state now, or `None` where it cannot be read.
    pub fn sample(&self) -> Option<GpuState> {
        let pci = self.pci.as_ref()?;
        let out = std::process::Command::new(NVIDIA_SMI)
            .args([QUERY, "--format=csv,noheader,nounits", "-i", pci])
            .output()
            .ok()
            .filter(|out| out.status.success())?;
        let text = String::from_utf8_lossy(&out.stdout);
        let fields: Vec<&str> = text.trim().split(',').map(str::trim).collect();
        let [sm, mem, mem_max, temp, reasons] = fields.as_slice() else {
            return None;
        };
        let reasons = u64::from_str_radix(reasons.trim_start_matches("0x"), 16).ok()?;
        Some(GpuState {
            sm_mhz: sm.parse().ok()?,
            mem_mhz: mem.parse().ok()?,
            mem_max_mhz: mem_max.parse().ok()?,
            temp_c: temp.parse().ok()?,
            slowed_by: SLOWING_REASONS
                .iter()
                .filter(|(bit, _)| reasons & bit != 0)
                .map(|&(_, name)| name)
                .collect(),
        })
    }
}

// the device's PCI address as nvidia-smi writes it, where it reports one (VK_EXT_pci_bus_info)
fn pci_address(device: &Device) -> Option<String> {
    let (instance, physical) = (device.instance(), device.physical());
    // SAFETY: the physical device came from this instance
    let extensions =
        unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    extensions
        .iter()
        .any(|ext| ext.extension_name_as_c_str() == Ok(ash::ext::pci_bus_info::NAME))
        .then(|| {
            let mut bus = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
            let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut bus);
            // SAFETY: as above, the extension is supported, and the chained struct outlives the call
            unsafe { instance.get_physical_device_properties2(physical, &mut props) };
            format!(
                "{:08X}:{:02X}:{:02X}.{:X}",
                bus.pci_domain, bus.pci_bus, bus.pci_device, bus.pci_function
            )
        })
}

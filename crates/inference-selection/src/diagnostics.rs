use std::path::{Path, PathBuf};
use std::time::Instant;

use hf_hub::{Cache, api::sync::ApiBuilder};
use serde::Serialize;
use sysinfo::{Disks, System};

#[cfg(any(feature = "cuda", feature = "metal"))]
use inference_core::MemoryUsage;
#[cfg(any(feature = "cuda", feature = "metal"))]
use inference_tensor::Device;

// nvidia-smi's header gives the CUDA version the driver supports; R615+ labels it `CUDA UMD Version:`.
const NVIDIA_SMI_CUDA_LABELS: [&str; 2] = ["CUDA UMD Version:", "CUDA Version:"];
const NVCC: &str = "nvcc";
const NVIDIA_SMI: &str = "nvidia-smi";
const XCODEBUILD: &str = "xcodebuild";
const NVCC_RELEASE_MARKER: &str = "release ";

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct CpuInfo {
    pub brand: Option<String>,
    pub logical_cores: usize,
    pub physical_cores: Option<usize>,
    pub avx: bool,
    pub avx2: bool,
    pub avx512: bool,
    pub fma: bool,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct MemoryInfo {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct DeviceInfo {
    pub kind: String,
    pub ordinal: Option<usize>,
    pub name: Option<String>,
    pub total_memory_bytes: Option<u64>,
    pub available_memory_bytes: Option<u64>,
    /// CUDA compute capability (major, minor) - None for non-CUDA devices
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute_capability: Option<(u32, u32)>,
    /// Whether this GPU runs the flash attention kernels (fattn's mma path: compute capability >= 7.5)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flash_attn_compatible: Option<bool>,
    /// Whether this GPU supports Flash Attention v3 (compute capability == 9.0, Hopper only)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flash_attn_v3_compatible: Option<bool>,
    /// Whether this device uses unified memory (GPU and CPU share the same physical RAM)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unified_memory: Option<bool>,
    /// Whether this build carries CUDA kernels for the device's arch; without them the device cannot be used
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernels_built: Option<bool>,
    /// A Vulkan device's kind: `discrete`, `integrated`, `virtual` or `cpu`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_type: Option<String>,
}

// fattn (inference-fattn) runs causal, packed and paged attention on Turing's mma or newer
#[cfg(feature = "cuda")]
const FLASH_ATTN_MIN_COMPUTE: (u32, u32) = (7, 5);
#[cfg(feature = "cuda")]
const FLASH_ATTN_V3_COMPUTE: (u32, u32) = (9, 0);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct BuildInfo {
    pub version: String,
    pub cuda: bool,
    pub metal: bool,
    pub cudnn: bool,
    pub flash_attn_v3: bool,
    pub cutile: bool,
    pub accelerate: bool,
    pub mkl: bool,
    pub git_revision: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cuda_toolkit_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cuda_toolkit_version_code: Option<u32>,
    /// The archs the CUDA kernels were built for (`86`, `90a`)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cuda_archs: Vec<String>,
}

/// Versions of the local tools the build's backends run against; each is `None` when not installed or not probed.
#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct ToolchainInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvcc: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvidia_driver: Option<String>,
    /// The newest CUDA version the installed driver supports.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver_cuda: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xcode: Option<String>,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct HfConnectivityInfo {
    /// Whether HuggingFace is reachable
    pub reachable: bool,
    /// Latency in milliseconds (if reachable)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    /// Whether the token is valid for gated models
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_valid_for_gated: Option<bool>,
    /// Error message if not reachable
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct SystemInfo {
    pub os: Option<String>,
    pub kernel: Option<String>,
    pub cpu: CpuInfo,
    pub memory: MemoryInfo,
    pub devices: Vec<DeviceInfo>,
    pub build: BuildInfo,
    pub hf_cache_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
#[serde(rename_all = "lowercase")]
pub enum DoctorStatus {
    Ok,
    Warn,
    Error,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct DoctorCheck {
    pub name: String,
    pub status: DoctorStatus,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct DoctorReport {
    pub system: SystemInfo,
    // Probing spawns nvcc/nvidia-smi/xcodebuild, so only the doctor pays for it, not `system_info`.
    #[serde(default)]
    pub toolchain: ToolchainInfo,
    pub checks: Vec<DoctorCheck>,
}

fn build_info() -> BuildInfo {
    BuildInfo {
        version: inference_core::INFERENCE_RS_VERSION.to_string(),
        cuda: cfg!(feature = "cuda"),
        metal: cfg!(feature = "metal"),
        cudnn: cfg!(feature = "cudnn"),
        flash_attn_v3: cfg!(feature = "flash-attn-v3"),
        cutile: cfg!(feature = "cutile"),
        accelerate: cfg!(feature = "accelerate"),
        mkl: cfg!(feature = "mkl"),
        git_revision: inference_core::INFERENCE_RS_GIT_REVISION.to_string(),
        cuda_toolkit_version: inference_nn::BUILD_CUDA_VERSION.map(str::to_string),
        cuda_toolkit_version_code: inference_nn::BUILD_CUDA_VERSION_CODE
            .and_then(|s| s.parse().ok()),
        #[cfg(feature = "cuda")]
        cuda_archs: inference_tensor::cuda_backend::kernels::ARCHS
            .iter()
            .map(|arch| arch.to_string())
            .collect(),
        #[cfg(not(feature = "cuda"))]
        cuda_archs: Vec::new(),
    }
}

fn collect_devices(sys: &System, memory: &MemoryInfo) -> Vec<DeviceInfo> {
    let mut devices = Vec::new();

    // CPU device
    let cpu_brand = sys.cpus().first().map(|c| c.brand().to_string());
    devices.push(DeviceInfo {
        kind: "cpu".to_string(),
        ordinal: None,
        name: cpu_brand,
        total_memory_bytes: Some(memory.total_bytes),
        available_memory_bytes: Some(memory.available_bytes),
        compute_capability: None,
        flash_attn_compatible: None,
        flash_attn_v3_compatible: None,
        unified_memory: None,
        kernels_built: None,
        device_type: None,
    });

    #[cfg(feature = "cuda")]
    {
        use inference_tensor::cuda_backend::{device_compute_cap, device_count, kernel_arch};
        // a device of an unbuilt arch refuses to open, so it is listed from the driver alone
        for ord in 0..device_count().unwrap_or(0) {
            let compute_cap = device_compute_cap(ord).ok();
            let kernels_built = compute_cap.map(|cc| kernel_arch(cc).is_some());
            let dev = Device::new_cuda(ord).ok();
            let mem = dev.as_ref().and_then(|dev| MemoryUsage.query(dev).ok());
            let compute_cap = compute_cap.map(|cc| ((cc / 10) as u32, (cc % 10) as u32));
            devices.push(DeviceInfo {
                kind: "cuda".to_string(),
                ordinal: Some(ord),
                name: None,
                total_memory_bytes: mem.as_ref().map(|m| m.total() as u64),
                available_memory_bytes: mem.as_ref().map(|m| m.available() as u64),
                compute_capability: compute_cap,
                flash_attn_compatible: compute_cap.map(|cc| cc >= FLASH_ATTN_MIN_COMPUTE),
                // FA3 is Hopper only
                flash_attn_v3_compatible: compute_cap.map(|cc| cc == FLASH_ATTN_V3_COMPUTE),
                unified_memory: dev
                    .as_ref()
                    .map(inference_nn::utils::normal::is_integrated_gpu),
                kernels_built,
                device_type: None,
            });
        }
    }

    #[cfg(feature = "metal")]
    {
        let total = candle_metal_kernels::metal::Device::all().len();
        for ord in 0..total {
            if let Ok(dev) = Device::new_metal(ord) {
                let mem = MemoryUsage.query(&dev).ok();
                let total = mem.map(|m| m.total() as u64);
                let avail = mem.map(|m| m.available() as u64);
                devices.push(DeviceInfo {
                    kind: "metal".to_string(),
                    ordinal: Some(ord),
                    name: None,
                    total_memory_bytes: total,
                    available_memory_bytes: avail,
                    compute_capability: None,
                    flash_attn_compatible: Some(true), // Metal always supports flash attention
                    flash_attn_v3_compatible: None,    // Flash Attn v3 is CUDA Hopper only
                    unified_memory: Some(true),        // Apple Silicon always uses unified memory
                    kernels_built: None,
                    device_type: None,
                });
            }
        }
    }

    // every device a Vulkan build can open, as `vulkan:N` numbers them (none in a build without Vulkan)
    for vk in inference_tensor::vulkan::devices().unwrap_or_default() {
        devices.push(DeviceInfo {
            kind: "vulkan".to_string(),
            ordinal: Some(vk.ordinal),
            name: Some(vk.name),
            total_memory_bytes: Some(vk.memory_bytes),
            available_memory_bytes: None,
            compute_capability: None,
            flash_attn_compatible: None,
            flash_attn_v3_compatible: None,
            unified_memory: Some(matches!(vk.kind, "integrated" | "cpu")),
            kernels_built: None,
            device_type: Some(vk.kind.to_string()),
        });
    }

    devices
}

/// Detect CPU extensions (AVX, AVX2, AVX-512, FMA)
fn detect_cpu_extensions() -> (bool, bool, bool, bool) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let avx = std::arch::is_x86_feature_detected!("avx");
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        let avx512 = std::arch::is_x86_feature_detected!("avx512f");
        let fma = std::arch::is_x86_feature_detected!("fma");
        (avx, avx2, avx512, fma)
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        (false, false, false, false)
    }
}

pub fn collect_system_info() -> SystemInfo {
    let mut sys = System::new_all();
    sys.refresh_all();

    let (avx, avx2, avx512, fma) = detect_cpu_extensions();

    let cpu = CpuInfo {
        brand: sys.cpus().first().map(|c| c.brand().to_string()),
        logical_cores: sys.cpus().len(),
        physical_cores: System::physical_core_count(),
        avx,
        avx2,
        avx512,
        fma,
    };

    let host = inference_quant::host_memory();
    let memory = MemoryInfo {
        total_bytes: host.total,
        available_bytes: host.available,
    };

    let hf_cache = Cache::from_env();
    let hf_cache_path = hf_cache.path().to_string_lossy().to_string();

    SystemInfo {
        os: System::name(),
        kernel: System::kernel_version(),
        cpu,
        devices: collect_devices(&sys, &memory),
        memory,
        build: build_info(),
        hf_cache_path: Some(hf_cache_path),
    }
}

/// Check HuggingFace connectivity and token validity by accessing a gated model
#[allow(clippy::cast_possible_truncation)]
pub fn check_hf_gated_access() -> HfConnectivityInfo {
    let start = Instant::now();

    if inference_core::is_hf_hub_offline() {
        return HfConnectivityInfo {
            reachable: false,
            latency_ms: None,
            token_valid_for_gated: None,
            error: Some(format!(
                "Skipped: `{}` is set; no network calls were made.",
                inference_core::HF_HUB_OFFLINE_ENV
            )),
        };
    }

    // Try to access a gated model (google/gemma-3-4b-it)
    let api_result = ApiBuilder::from_env()
        .with_progress(false)
        .build()
        .and_then(|api| api.model("google/gemma-3-4b-it".to_string()).info());

    let latency_ms = start.elapsed().as_millis() as u64;

    match api_result {
        Ok(_) => HfConnectivityInfo {
            reachable: true,
            latency_ms: Some(latency_ms),
            token_valid_for_gated: Some(true),
            error: None,
        },
        Err(e) => {
            let error_str = e.to_string();
            // Check if it's an auth error vs network error
            let is_auth_error = error_str.contains("401")
                || error_str.contains("403")
                || error_str.contains("unauthorized")
                || error_str.contains("Unauthorized")
                || error_str.contains("Access denied")
                || error_str.contains("gated");

            if is_auth_error {
                // Network works, but token is invalid/missing
                HfConnectivityInfo {
                    reachable: true,
                    latency_ms: Some(latency_ms),
                    token_valid_for_gated: Some(false),
                    error: Some("Token invalid or missing for gated models".to_string()),
                }
            } else {
                // Network/other error
                HfConnectivityInfo {
                    reachable: false,
                    latency_ms: None,
                    token_valid_for_gated: None,
                    error: Some(error_str),
                }
            }
        }
    }
}

fn disk_usage_for(path: &Path) -> Option<(u64, u64)> {
    let disks = Disks::new_with_refreshed_list();
    let mut best: Option<(usize, u64, u64)> = None;
    for disk in disks.list() {
        let mount = disk.mount_point();
        if path.starts_with(mount) {
            let len = mount.as_os_str().len();
            let avail = disk.available_space();
            let total = disk.total_space();
            if best.map(|b| len > b.0).unwrap_or(true) {
                best = Some((len, avail, total));
            }
        }
    }
    best.map(|(_, avail, total)| (avail, total))
}

fn probe_toolchain() -> ToolchainInfo {
    let mut toolchain = ToolchainInfo::default();
    if cfg!(feature = "cuda") {
        toolchain.nvcc = command_stdout(NVCC, &["--version"]).map(|out| parse_nvcc_version(&out));
        toolchain.nvidia_driver = command_stdout(
            NVIDIA_SMI,
            &["--query-gpu=driver_version", "--format=csv,noheader"],
        )
        .and_then(|out| join_distinct_lines(&out));
        toolchain.driver_cuda = command_stdout(NVIDIA_SMI, &[])
            .and_then(|out| parse_nvidia_smi_cuda_version(&out).map(str::to_string));
    }
    if cfg!(feature = "metal") {
        toolchain.xcode =
            command_stdout(XCODEBUILD, &["-version"]).and_then(|out| parse_xcode_version(&out));
    }
    toolchain
}

fn command_stdout(cmd: &str, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new(cmd).args(args).output().ok()?;
    let stdout = String::from_utf8(output.stdout).ok()?;
    let trimmed = stdout.trim();
    (output.status.success() && !trimmed.is_empty()).then(|| trimmed.to_string())
}

/// `12.8` from `nvcc --version`'s `Cuda compilation tools, release 12.8, V12.8.93` line.
fn parse_nvcc_version(output: &str) -> String {
    let line = output
        .lines()
        .map(str::trim)
        .find(|line| line.contains(NVCC_RELEASE_MARKER))
        .or_else(|| output.lines().next().map(str::trim))
        .unwrap_or_default();
    line.split_once(NVCC_RELEASE_MARKER)
        .and_then(|(_, after)| after.split(',').next())
        .map_or(line, str::trim)
        .to_string()
}

// One driver version per GPU; they are normally all the same.
fn join_distinct_lines(output: &str) -> Option<String> {
    let mut lines: Vec<&str> = output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    lines.sort_unstable();
    lines.dedup();
    (!lines.is_empty()).then(|| lines.join(", "))
}

/// `Xcode 16.2 (Build version 16C5032a)` from `xcodebuild -version`.
fn parse_xcode_version(output: &str) -> Option<String> {
    let mut lines = output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty());
    let xcode = lines.next()?;
    Some(match lines.next() {
        Some(build) => format!("{xcode} ({build})"),
        None => xcode.to_string(),
    })
}

/// The CUDA version (e.g. `"13.4"`) the driver supports, from `nvidia-smi`'s plain output.
pub fn parse_nvidia_smi_cuda_version(output: &str) -> Option<&str> {
    let rest = NVIDIA_SMI_CUDA_LABELS
        .iter()
        .find_map(|label| output.split_once(label))?
        .1
        .trim_start();
    let version = rest
        .split(|c: char| !(c.is_ascii_digit() || c == '.'))
        .next()?;
    (!version.is_empty()).then_some(version)
}

#[cfg(feature = "cuda")]
fn cuda_version_code(version: &str) -> Option<u32> {
    let mut parts = version.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next().unwrap_or("0").parse().ok()?;
    Some(major * 100 + minor)
}

#[cfg(feature = "cuda")]
fn cuda_version_code_to_string(code: u32) -> String {
    format!("{}.{}", code / 100, code % 100)
}

pub fn run_doctor() -> DoctorReport {
    let system = collect_system_info();
    let toolchain = probe_toolchain();
    let mut checks = Vec::new();

    // CPU extensions check (ARM-aware)
    {
        let is_arm = cfg!(any(target_arch = "aarch64", target_arch = "arm"));

        if is_arm {
            // ARM CPUs use NEON, not AVX - no warning needed
            checks.push(DoctorCheck {
                name: "cpu_extensions".to_string(),
                status: DoctorStatus::Ok,
                message: "CPU: ARM architecture (uses NEON)".to_string(),
                suggestion: None,
            });
        } else {
            // x86/x86_64 - check for AVX extensions
            let mut extensions = Vec::new();
            if system.cpu.avx {
                extensions.push("AVX");
            }
            if system.cpu.avx2 {
                extensions.push("AVX2");
            }
            if system.cpu.fma {
                extensions.push("FMA");
            }
            if system.cpu.avx512 {
                extensions.push("AVX-512");
            }

            let has_avx2 = system.cpu.avx2;
            let ext_str = if extensions.is_empty() {
                "none detected".to_string()
            } else {
                extensions.join(", ")
            };

            checks.push(DoctorCheck {
                name: "cpu_extensions".to_string(),
                status: if has_avx2 {
                    DoctorStatus::Ok
                } else {
                    DoctorStatus::Warn
                },
                message: format!("CPU extensions: {ext_str}"),
                suggestion: if !has_avx2 {
                    Some("AVX2 is recommended for optimal GGML performance on x86.".to_string())
                } else {
                    None
                },
            });
        }
    }

    // Binary vs hardware mismatch check
    {
        let has_cuda_device = system.devices.iter().any(|d| d.kind == "cuda");
        let has_metal_device = system.devices.iter().any(|d| d.kind == "metal");

        if has_cuda_device && !system.build.cuda {
            checks.push(DoctorCheck {
                name: "binary_hardware_match".to_string(),
                status: DoctorStatus::Error,
                message: "NVIDIA GPU detected but binary compiled without CUDA support."
                    .to_string(),
                suggestion: Some("Reinstall with CUDA: cargo install --features cuda".to_string()),
            });
        } else if has_metal_device && !system.build.metal {
            checks.push(DoctorCheck {
                name: "binary_hardware_match".to_string(),
                status: DoctorStatus::Error,
                message: "Apple GPU detected but binary compiled without Metal support."
                    .to_string(),
                suggestion: Some(
                    "Reinstall with Metal: cargo install --features metal".to_string(),
                ),
            });
        } else {
            checks.push(DoctorCheck {
                name: "binary_hardware_match".to_string(),
                status: DoctorStatus::Ok,
                message: "Binary features match detected hardware.".to_string(),
                suggestion: None,
            });
        }
    }

    #[cfg(feature = "cuda")]
    {
        let has_cuda_device = system.devices.iter().any(|d| d.kind == "cuda");
        if system.build.cuda && has_cuda_device {
            match (
                system.build.cuda_toolkit_version_code,
                toolchain.driver_cuda.as_deref().and_then(cuda_version_code),
            ) {
                (Some(build_code), Some(driver_code)) if build_code > driver_code => {
                    checks.push(DoctorCheck {
                        name: "cuda_build_driver_compatibility".to_string(),
                        status: DoctorStatus::Error,
                        message: format!(
                            "CUDA binary was built with CUDA {}, but the NVIDIA driver supports CUDA {}.",
                            cuda_version_code_to_string(build_code),
                            cuda_version_code_to_string(driver_code),
                        ),
                        suggestion: Some(
                            "Install a matching prebuilt, rebuild with a CUDA toolkit no newer than the driver supports, or upgrade the NVIDIA driver."
                                .to_string(),
                        ),
                    });
                }
                (Some(build_code), Some(driver_code)) => {
                    checks.push(DoctorCheck {
                        name: "cuda_build_driver_compatibility".to_string(),
                        status: DoctorStatus::Ok,
                        message: format!(
                            "CUDA build/driver compatibility: build CUDA {}, driver supports CUDA {}.",
                            cuda_version_code_to_string(build_code),
                            cuda_version_code_to_string(driver_code),
                        ),
                        suggestion: None,
                    });
                }
                (None, _) => {
                    checks.push(DoctorCheck {
                        name: "cuda_build_driver_compatibility".to_string(),
                        status: DoctorStatus::Warn,
                        message: "CUDA build toolkit version is unknown.".to_string(),
                        suggestion: Some(
                            "Rebuild with the current release so doctor can verify driver compatibility."
                                .to_string(),
                        ),
                    });
                }
                (_, None) => {
                    checks.push(DoctorCheck {
                        name: "cuda_build_driver_compatibility".to_string(),
                        status: DoctorStatus::Warn,
                        message: "NVIDIA driver CUDA compatibility version could not be detected."
                            .to_string(),
                        suggestion: Some(
                            "Check that nvidia-smi is available and working.".to_string(),
                        ),
                    });
                }
            }
        }
    }

    // Unified memory detection
    for dev in system
        .devices
        .iter()
        .filter(|d| d.unified_memory == Some(true))
    {
        let kind = &dev.kind;
        let ord = dev.ordinal.map(|o| format!(" {o}")).unwrap_or_default();
        checks.push(DoctorCheck {
            name: format!("{}_{}_unified_memory", kind, dev.ordinal.unwrap_or(0)),
            status: DoctorStatus::Ok,
            message: format!(
                "{}{}: unified memory detected. GPU and CPU share the same physical RAM.",
                kind.to_uppercase(),
                ord,
            ),
            suggestion: None,
        });
    }

    // CUDA compute capability + flash attention / FA3 check
    #[cfg(feature = "cuda")]
    {
        for dev in system.devices.iter().filter(|d| d.kind == "cuda") {
            if let (Some(ord), Some((major, minor)), Some(false)) =
                (dev.ordinal, dev.compute_capability, dev.kernels_built)
            {
                checks.push(DoctorCheck {
                    name: format!("cuda_{ord}_kernels_missing"),
                    status: DoctorStatus::Error,
                    message: format!(
                        "GPU {ord}: compute {major}.{minor} has no kernels in this build (sm_{}).",
                        system.build.cuda_archs.join(", sm_")
                    ),
                    suggestion: Some(format!(
                        "Rebuild with CUDA_COMPUTE_CAP listing {major}{minor}, or use a build for this GPU."
                    )),
                });
                continue;
            }
            if let (Some(ord), Some((major, minor))) = (dev.ordinal, dev.compute_capability) {
                let fa_ok = dev.flash_attn_compatible.unwrap_or(false);
                let fa_v3_ok = dev.flash_attn_v3_compatible.unwrap_or(false);

                // Build status strings with emojis
                let fa_str = if fa_ok {
                    "✅"
                } else {
                    "❌ (requires Turing/Compute 7.5, attention runs eagerly)"
                };
                let fa_v3_str = if fa_v3_ok {
                    "✅"
                } else {
                    "❌ (requires Hopper/Compute 9.0)"
                };

                checks.push(DoctorCheck {
                    name: format!("cuda_{}_compute", ord),
                    status: DoctorStatus::Ok,
                    message: format!(
                        "GPU {}: compute {}.{} - Flash Attn {}, v3 {}",
                        ord, major, minor, fa_str, fa_v3_str
                    ),
                    suggestion: None,
                });

                // Warn if hardware supports flash attn v3 but binary doesn't have it
                if fa_v3_ok && !system.build.flash_attn_v3 {
                    checks.push(DoctorCheck {
                        name: format!("cuda_{}_flash_attn_v3_missing", ord),
                        status: DoctorStatus::Warn,
                        message: format!(
                            "GPU {} supports Flash Attention v3 but binary compiled without it.",
                            ord
                        ),
                        suggestion: Some(
                            "Reinstall with: cargo install --features flash-attn-v3".to_string(),
                        ),
                    });
                }
            }
        }
    }

    #[cfg(feature = "cutile")]
    {
        for dev in system.devices.iter().filter(|d| d.kind == "cuda") {
            let Some(ord) = dev.ordinal else {
                continue;
            };
            let Ok(device) = Device::new_cuda(ord) else {
                continue;
            };
            let Ok(cuda) = device.as_cuda_device() else {
                continue;
            };
            let (status, message, suggestion) = if !inference_quant::cutile::device_supported(cuda)
            {
                (
                    DoctorStatus::Warn,
                    format!("GPU {ord}: cuTile is compiled in but this CUDA/SM pair is unsupported."),
                    Some("Use a supported release artifact or rebuild with the required CUDA toolkit.".to_string()),
                )
            } else if inference_quant::cutile::jit_available(cuda) {
                (
                    DoctorStatus::Ok,
                    format!("GPU {ord}: cuTile runtime tooling and tileiras target are ready."),
                    None,
                )
            } else {
                (
                    DoctorStatus::Warn,
                    format!(
                        "GPU {ord}: cuTile runtime tooling is unavailable; native CUDA and CUTLASS fallbacks remain active."
                    ),
                    Some(
                        "Install NVIDIA tileiras and put it on PATH or set CUTILE_TILEIRAS_PATH."
                            .to_string(),
                    ),
                )
            };
            checks.push(DoctorCheck {
                name: format!("cuda_{ord}_cutile_jit"),
                status,
                message,
                suggestion,
            });
        }
    }

    let hf_cache_path = system
        .hf_cache_path
        .as_ref()
        .map(PathBuf::from)
        .unwrap_or_else(|| Cache::from_env().path().clone());

    if std::fs::create_dir_all(&hf_cache_path).is_err() {
        checks.push(DoctorCheck {
            name: "hf_cache_writable".to_string(),
            status: DoctorStatus::Error,
            message: format!(
                "Cannot create or access Hugging Face cache dir at {}",
                hf_cache_path.display()
            ),
            suggestion: Some("Set HF_HOME or fix permissions.".to_string()),
        });
    } else {
        checks.push(DoctorCheck {
            name: "hf_cache_writable".to_string(),
            status: DoctorStatus::Ok,
            message: format!(
                "Hugging Face cache dir is writable: {}",
                hf_cache_path.display()
            ),
            suggestion: None,
        });
    }

    // HuggingFace connectivity + gated model access check
    {
        let hf_info = check_hf_gated_access();
        if hf_info.reachable {
            if hf_info.token_valid_for_gated == Some(true) {
                checks.push(DoctorCheck {
                    name: "hf_connectivity".to_string(),
                    status: DoctorStatus::Ok,
                    message: format!(
                        "Hugging Face: connected ({}ms), token valid for allowed gated models.",
                        hf_info.latency_ms.unwrap_or(0)
                    ),
                    suggestion: None,
                });
            } else {
                checks.push(DoctorCheck {
                    name: "hf_connectivity".to_string(),
                    status: DoctorStatus::Warn,
                    message: format!(
                        "Hugging Face: connected ({}ms), but token invalid/missing.",
                        hf_info.latency_ms.unwrap_or(0)
                    ),
                    suggestion: Some(
                        "Run `huggingface-cli login` or set HF_TOKEN to access gated models."
                            .to_string(),
                    ),
                });
            }
        } else {
            checks.push(DoctorCheck {
                name: "hf_connectivity".to_string(),
                status: DoctorStatus::Error,
                message: format!(
                    "Hugging Face: unreachable - {}",
                    hf_info.error.unwrap_or_else(|| "unknown error".to_string())
                ),
                suggestion: Some(
                    "Check your internet connection and firewall settings.".to_string(),
                ),
            });
        }
    }

    if let Some((avail, total)) = disk_usage_for(&hf_cache_path) {
        let min_free = 10_u64 * 1024 * 1024 * 1024;
        let status = if avail < min_free {
            DoctorStatus::Warn
        } else {
            DoctorStatus::Ok
        };
        checks.push(DoctorCheck {
            name: "disk_space".to_string(),
            status,
            #[allow(clippy::cast_precision_loss)]
            message: format!(
                "Disk free: {:.1} GB / {:.1} GB on the volume containing the HF cache at {}.",
                avail as f64 / 1e9,
                total as f64 / 1e9,
                hf_cache_path.display()
            ),
            suggestion: if avail < min_free {
                Some("Free up disk space or move HF cache.".to_string())
            } else {
                None
            },
        });
    }

    let has_cuda = system.devices.iter().any(|d| d.kind == "cuda");

    if system.build.cuda && !has_cuda {
        checks.push(DoctorCheck {
            name: "cuda_devices".to_string(),
            status: DoctorStatus::Warn,
            message: "CUDA support is enabled but no CUDA devices were found.".to_string(),
            suggestion: Some("Check NVIDIA driver installation.".to_string()),
        });
    }

    DoctorReport {
        system,
        toolchain,
        checks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER_R580: &str =
        "| NVIDIA-SMI 580.178.04   Driver Version: 580.178.04   CUDA Version: 13.0 |";
    const HEADER_R615: &str =
        "| NVIDIA-SMI 615.71.09   KMD Version: 615.71.09   CUDA UMD Version: 13.4 |";

    #[test]
    fn toolchain_probe_outputs_parse() {
        let nvcc = "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 12.8, V12.8.93\n";
        assert_eq!(parse_nvcc_version(nvcc), "12.8");
        assert_eq!(
            parse_nvcc_version("some other tool 1.0"),
            "some other tool 1.0"
        );
        assert_eq!(
            join_distinct_lines("615.71.09\n615.71.09\n").as_deref(),
            Some("615.71.09")
        );
        assert_eq!(join_distinct_lines("\n"), None);
        assert_eq!(
            parse_xcode_version("Xcode 16.2\nBuild version 16C5032a\n").as_deref(),
            Some("Xcode 16.2 (Build version 16C5032a)")
        );
    }

    #[test]
    fn both_nvidia_smi_headers_give_the_cuda_version() {
        assert_eq!(parse_nvidia_smi_cuda_version(HEADER_R580), Some("13.0"));
        assert_eq!(parse_nvidia_smi_cuda_version(HEADER_R615), Some("13.4"));
        assert_eq!(parse_nvidia_smi_cuda_version("No devices were found"), None);
        assert_eq!(parse_nvidia_smi_cuda_version("CUDA Version: N/A"), None);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn the_driver_version_code_reads_the_renamed_label() {
        let version = parse_nvidia_smi_cuda_version(HEADER_R615).unwrap();
        assert_eq!(cuda_version_code(version), Some(1304));
    }
}

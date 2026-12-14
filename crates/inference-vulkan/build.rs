//! Compiles `shaders/*.comp` to SPIR-V with `glslc` (or `$GLSLC`) and writes `shaders.rs`, one embedded module each.

use std::path::{Path, PathBuf};
use std::process::Command;

const SHADER_DIR: &str = "shaders";
const GLSLC_ENV: &str = "GLSLC";
const KIT_INCLUDE_ENV: &str = "DEP_VULKAN_KERNEL_KIT_INCLUDE";
const TARGET_ENV: &str = "--target-env=vulkan1.2";
// NV_cooperative_matrix2 shaders take SPIR-V 1.6; a glslc too old for them (the probe fails) leaves them empty, and the
// device without
const CM2_MARK: &str = "_cm2";
const CM2_TARGET_ENV: &str = "--target-env=vulkan1.3";

fn main() {
    println!("cargo:rerun-if-changed={SHADER_DIR}");
    println!("cargo:rerun-if-env-changed={GLSLC_ENV}");
    if std::env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        return;
    }
    println!("cargo:rerun-if-changed={}", kit_include());
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let glslc = std::env::var(GLSLC_ENV).unwrap_or_else(|_| "glslc".into());
    let mut sources: Vec<PathBuf> = std::fs::read_dir(SHADER_DIR)
        .expect("the crate ships its shaders")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "comp"))
        .collect();
    sources.sort();
    let cm2_glslc = cm2_supported(&glslc, &out);
    let name = |source: &Path| -> String {
        source
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("shader names are UTF-8")
            .to_string()
    };
    // each shader's glslc in parallel, as many at once as cargo gives the build jobs
    let jobs = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let compiled: Vec<std::sync::OnceLock<bool>> =
        sources.iter().map(|_| std::sync::OnceLock::new()).collect();
    std::thread::scope(|scope| {
        for _ in 0..jobs.min(sources.len()) {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(source) = sources.get(i) else {
                        break;
                    };
                    let name = name(source);
                    let target = if name.contains(CM2_MARK) {
                        CM2_TARGET_ENV
                    } else {
                        TARGET_ENV
                    };
                    let ok = compile(&glslc, target, source, &out.join(format!("{name}.spv")));
                    compiled[i].set(ok).expect("each shader compiles once");
                }
            });
        }
    });
    let mut table = String::new();
    // each built shader's source, so a recorded dispatch names the file its variants compile from
    let mut paths = String::new();
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    for (source, ok) in sources.iter().zip(&compiled) {
        let name = name(source);
        let spv = out.join(format!("{name}.spv"));
        let cm2 = name.contains(CM2_MARK);
        if *ok.get().expect("every shader compiled") {
            table.push_str(&format!(
                "pub(crate) const {}: &[u8] = include_bytes!({:?});\n",
                name.to_uppercase(),
                spv
            ));
            paths.push_str(&format!(
                "    ({}, {:?}),\n",
                name.to_uppercase(),
                manifest.join(source)
            ));
        } else if cm2 && !cm2_glslc {
            println!(
                "cargo:warning={glslc} cannot compile {name} (NV_cooperative_matrix2); it stays empty"
            );
            table.push_str(&format!(
                "pub(crate) const {}: &[u8] = &[];\n",
                name.to_uppercase()
            ));
        } else {
            panic!("{glslc} failed on {}", source.display());
        }
    }
    table.push_str(&format!(
        "pub(crate) const SOURCES: &[(&[u8], &str)] = &[\n{paths}];\n"
    ));
    std::fs::write(out.join("shaders.rs"), table).expect("OUT_DIR is writable");
}

fn cm2_supported(glslc: &str, out: &Path) -> bool {
    let probe = out.join("cm2_probe.comp");
    std::fs::write(&probe, CM2_PROBE).expect("OUT_DIR is writable");
    compile(glslc, CM2_TARGET_ENV, &probe, &out.join("cm2_probe.spv"))
}

const CM2_PROBE: &str =
    "#version 450\n#extension GL_NV_cooperative_matrix2 : require\nvoid main() {}\n";

// the kit's shader includes (`kit_matrix_layout.glsl`), from its build script
fn kit_include() -> String {
    std::env::var(KIT_INCLUDE_ENV)
        .expect("vulkan-kernel-kit's build script names its include directory")
}

fn compile(glslc: &str, target: &str, source: &Path, spv: &Path) -> bool {
    let status = Command::new(glslc)
        .args([target, "-O", "-Werror"])
        .arg(format!("-I{}", kit_include()))
        .arg(source)
        .arg("-o")
        .arg(spv)
        .status()
        .unwrap_or_else(|err| panic!("the `vulkan` feature compiles its shaders with {glslc} ({err}); install shaderc or set {GLSLC_ENV}"));
    status.success()
}

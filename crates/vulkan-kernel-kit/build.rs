//! Under the `residency` feature, compiles RUNTIME_SHADERS (the residency probe) to SPIR-V with `glslc` (or `$GLSLC`)
//! into `runtime_shaders.rs`, and under `bench` the rest of `shaders/*.comp` (the built-in measuring kernels) into
//! `shaders.rs`, one embedded constant each.

use std::path::PathBuf;
use std::process::Command;

const SHADER_DIR: &str = "shaders";
// the `residency` feature's kernels: `resident`'s probe of a compute unit's shared memory
const RUNTIME_SHADERS: [&str; 1] = ["residency"];
const GLSLC_ENV: &str = "GLSLC";
const TARGET_ENV: &str = "--target-env=vulkan1.2";
// the newer element types' extensions come with SPIR-V 1.6
const TARGET_ENV_13: &str = "--target-env=vulkan1.3";
const MATRIX_DIR: &str = "shaders/matrix";
const MATRIX_KERNELS: [&str; 3] = ["check", "peak", "layout"];
// GLSL the kit's users include (`#include "kit_matrix_layout.glsl"`), passed to their build scripts as
// DEP_VULKAN_KERNEL_KIT_INCLUDE
const INCLUDE_DIR: &str = "shaders/include";
// operand, accumulator, GLSL types, the operand's values a 32-bit word, and its defines: each pair's check, peak and
// layout kernels (its shape and widths are specialization constants)
const MATRIX_PAIRS: [(&str, &str, &str, &str, u32, &str); 12] = [
    ("f16", "f16", "float16_t", "float16_t", 2, ""),
    ("f16", "f32", "float16_t", "float", 2, ""),
    ("bf16", "f16", "bfloat16_t", "float16_t", 2, "BF16"),
    ("bf16", "f32", "bfloat16_t", "float", 2, "BF16"),
    ("e4m3", "f16", "floate4m3_t", "float16_t", 4, "E4M3"),
    ("e4m3", "f32", "floate4m3_t", "float", 4, "E4M3"),
    ("e5m2", "f16", "floate5m2_t", "float16_t", 4, "E5M2"),
    ("e5m2", "f32", "floate5m2_t", "float", 4, "E5M2"),
    ("i8", "i32", "int8_t", "int32_t", 4, "INTEGER"),
    ("i8", "u32", "int8_t", "uint32_t", 4, "INTEGER"),
    ("u8", "i32", "uint8_t", "int32_t", 4, "INTEGER"),
    ("u8", "u32", "uint8_t", "uint32_t", 4, "INTEGER"),
];

fn main() {
    println!("cargo:rerun-if-changed={SHADER_DIR}");
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    println!("cargo:include={}", manifest.join(INCLUDE_DIR).display());
    println!("cargo:rerun-if-env-changed={GLSLC_ENV}");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let glslc = std::env::var(GLSLC_ENV).unwrap_or_else(|_| "glslc".into());
    if std::env::var_os("CARGO_FEATURE_RESIDENCY").is_none() {
        return;
    }
    let mut runtime = String::new();
    for name in RUNTIME_SHADERS {
        let source = PathBuf::from(SHADER_DIR).join(format!("{name}.comp"));
        runtime.push_str(&compile(&glslc, &source, name, &out));
    }
    std::fs::write(out.join("runtime_shaders.rs"), runtime).expect("OUT_DIR is writable");
    if std::env::var_os("CARGO_FEATURE_BENCH").is_none() {
        return;
    }
    let mut sources: Vec<PathBuf> = std::fs::read_dir(SHADER_DIR)
        .expect("the crate ships its shaders")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "comp"))
        .filter(|path| {
            path.file_stem()
                .is_none_or(|stem| !RUNTIME_SHADERS.iter().any(|r| stem == *r))
        })
        .collect();
    sources.sort();
    let mut table = String::new();
    for source in &sources {
        let name = source
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("shader names are UTF-8");
        table.push_str(&compile(&glslc, source, name, &out));
    }
    table.push_str(&matrix_kernels(&glslc, &out));
    std::fs::write(out.join("shaders.rs"), table).expect("OUT_DIR is writable");
}

// `source` as SPIR-V in OUT_DIR, and the constant that embeds it
fn compile(glslc: &str, source: &std::path::Path, name: &str, out: &std::path::Path) -> String {
    let spv = out.join(format!("{name}.spv"));
    let status = Command::new(glslc)
        .args([TARGET_ENV, "-O", "-Werror"])
        .arg(source)
        .arg("-o")
        .arg(&spv)
        .status()
        .unwrap_or_else(|err| {
            panic!("the kit compiles its shaders with {glslc} ({err}); install shaderc or set {GLSLC_ENV}")
        });
    assert!(status.success(), "{glslc} failed on {}", source.display());
    format!(
        "pub(crate) const {}: &[u8] = include_bytes!({spv:?});\n",
        name.to_uppercase()
    )
}

// `MATRIX`: (operand, accumulator, check, peak and layout SPIR-V) for each pair this glslc compiles; one it cannot (a
// glslc without bf16 or fp8) is left out with a warning, and the roofline reports it unbuilt
fn matrix_kernels(glslc: &str, out: &std::path::Path) -> String {
    let mut table = String::from(
        "pub(crate) type MatrixKernels = (&'static str, &'static str, &'static [u8], &'static [u8], &'static [u8]);\n\
         pub(crate) const MATRIX: &[MatrixKernels] = &[\n",
    );
    for (operand, accumulator, ab, acc, per_word, flag) in MATRIX_PAIRS {
        let target = if matches!(flag, "BF16" | "E4M3" | "E5M2") {
            TARGET_ENV_13
        } else {
            TARGET_ENV
        };
        let mut built = Vec::new();
        for kernel in MATRIX_KERNELS {
            let spv = out.join(format!("matrix_{kernel}_{operand}_{accumulator}.spv"));
            let mut command = Command::new(glslc);
            command
                .args([target, "-O", "-Werror"])
                .arg(format!("-DAB={ab}"))
                .arg(format!("-DACC={acc}"))
                .arg(format!("-DPER_WORD={per_word}"));
            if !flag.is_empty() {
                command.arg(format!("-D{flag}"));
            }
            let output = command
                .arg(format!("{MATRIX_DIR}/{kernel}.comp"))
                .arg("-o")
                .arg(&spv)
                .output()
                .expect("glslc ran for the shaders above");
            if output.status.success() {
                built.push(spv);
            } else {
                println!(
                    "cargo:warning={glslc} cannot build the {operand} into {accumulator} matrix kernels; the roofline \
                     leaves them out"
                );
                break;
            }
        }
        if let [check, peak, layout] = built.as_slice() {
            table.push_str(&format!(
                "    ({operand:?}, {accumulator:?}, include_bytes!({check:?}), include_bytes!({peak:?}), \
                 include_bytes!({layout:?})),\n"
            ));
        }
    }
    table.push_str("];\n");
    table
}

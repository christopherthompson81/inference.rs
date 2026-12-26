#[cfg(feature = "metal")]
include!("src/metal_backend/source_set.rs");

#[cfg(feature = "metal")]
fn main() -> Result<(), String> {
    inference_metal_compile::compile_metallibs(&TENSOR_METAL_SOURCE_SET)
}

#[cfg(not(feature = "metal"))]
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
}

inference_metal_compile::metal_source_set! {
    pub const TENSOR_METAL_SOURCE_SET;
    library_name: "inference_tensor",
    source_dir: "kernels/metal",
    metal_sources: ["grouped_conv1d", "layer_norm", "rms_norm"],
    header_sources: [],
    include_only_sources: [],
}

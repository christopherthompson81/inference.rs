inference_metal_compile::metal_source_set! {
    pub const TENSOR_METAL_SOURCE_SET;
    library_name: "inference_tensor",
    source_dir: "kernels/metal",
    metal_sources: ["attention", "grouped_conv1d", "layer_norm", "rms_norm", "softmax", "sum"],
    header_sources: ["rows"],
    include_only_sources: [],
}

//! Loads diffusion-model weights from a GGUF file, with linears served quantized and other tensors materialized.

use std::{collections::HashMap, path::Path, sync::Arc};

use inference_quant::{
    GgufArchive, GgufBindingMap, GgufTensorBinding, GgufWeightSource, ShardedVarBuilder,
};
use inference_tensor::{DType, Device, Result};

pub const GGUF_EXTENSION: &str = "gguf";
// GGUFs converted from ComfyUI checkpoints keep its wrapper prefix on every FLUX tensor.
const COMFY_FLUX_PREFIX: &str = "model.diffusion_model.";
// HiDream-O1's checkpoint carries Qwen3-VL's lm_head, which the denoiser never reads
const HIDREAM_UNREAD: [&str; 1] = ["lm_head."];

/// A var builder over `path`, naming each GGUF tensor by `native_name` (tensors it maps to `None` are skipped).
pub fn var_builder(
    path: &Path,
    native_name: impl Fn(&str) -> Option<String>,
    dtype: DType,
    device: &Device,
) -> Result<(ShardedVarBuilder, HashMap<String, Vec<usize>>)> {
    let archive = Arc::new(GgufArchive::open_file(path)?);
    let mut bindings = GgufBindingMap::new();
    for gguf_name in archive.tensors().keys() {
        if let Some(native) = native_name(gguf_name) {
            bindings.insert(native, GgufTensorBinding::tensor(gguf_name.clone()));
        }
    }
    let source = Arc::new(GgufWeightSource::new(archive, &bindings, dtype)?);
    let shapes = source.tensor_shapes().clone();
    Ok((source.sharded_var_builder(device.clone()), shapes))
}

/// A FLUX GGUF's tensor names as the model loads them (BFL naming).
pub fn flux_native_name(gguf_name: &str) -> Option<String> {
    Some(
        gguf_name
            .strip_prefix(COMFY_FLUX_PREFIX)
            .unwrap_or(gguf_name)
            .to_string(),
    )
}

/// A HiDream-O1 GGUF's tensor names, already Hugging Face's, less the ones the denoiser never loads.
pub fn hidream_native_name(gguf_name: &str) -> Option<String> {
    (!HIDREAM_UNREAD.iter().any(|p| gguf_name.starts_with(p))).then(|| gguf_name.to_string())
}

/// llama.cpp's `t5encoder` tensor names as the Hugging Face T5 encoder names, for the gated T5s diffusion models read.
pub fn t5_native_name(gguf_name: &str) -> Option<String> {
    inference_nn::t5::gguf_names::t5_native_name(gguf_name, true)
}

#[cfg(test)]
mod tests {
    use super::{flux_native_name, hidream_native_name};

    #[test]
    fn hidream_names_keep_the_vision_tower_and_skip_lm_head() {
        for name in [
            "model.x_embedder.proj1.weight",
            "model.visual.merger.norm.weight",
        ] {
            assert_eq!(hidream_native_name(name).as_deref(), Some(name));
        }
        assert_eq!(hidream_native_name("lm_head.weight"), None);
    }

    #[test]
    fn flux_names_drop_the_comfy_wrapper_prefix() {
        for name in ["img_in.weight", "model.diffusion_model.img_in.weight"] {
            assert_eq!(flux_native_name(name).as_deref(), Some("img_in.weight"));
        }
    }
}

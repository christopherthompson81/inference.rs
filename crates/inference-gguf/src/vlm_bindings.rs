//! GGUF mmproj binding entries for CogVLM.

use anyhow::Result;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};

pub const COGVLM_PROJECTOR: &str = "cogvlm";
pub const COGVLM_TEXT_ARCH: &str = "cogvlm";

pub fn build_passthrough_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let mut map = GgufBindingMap::new();
    for name in archive.tensors().keys() {
        map.insert(name.clone(), GgufTensorBinding::Tensor(name.clone()));
    }
    Ok(map)
}

//! GGUF mmproj binding entries for the #590 VLM families:
//! LightOnOCR, Youtu-VL, Janus Pro, Sarashina2-Vision, CogVLM, and SenseNova U1.

use anyhow::Result;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};

pub const LIGHTON_OCR_PROJECTOR: &str = "lightonocr";
pub const LIGHTON_OCR_TEXT_ARCH: &str = "qwen3";

pub const YOUTU_VL_PROJECTOR: &str = "youtuvl";
pub const YOUTU_VL_TEXT_ARCH: &str = "deepseek2";

pub const JANUS_PRO_PROJECTOR: &str = "janus_pro";
pub const JANUS_PRO_TEXT_ARCH: &str = "llama";

pub const SARASHINA2_VISION_PROJECTOR: &str = "qwen2vl";
pub const SARASHINA2_VISION_TEXT_ARCH: &str = "llama";

pub const COGVLM_PROJECTOR: &str = "cogvlm";
pub const COGVLM_TEXT_ARCH: &str = "cogvlm";

pub const SENSENOVA_U1_PROJECTOR: &str = "sensenova_u1";
pub const SENSENOVA_U1_TEXT_ARCH: &str = "sensenova_u1";

pub fn build_passthrough_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let mut map = GgufBindingMap::new();
    for name in archive.tensors().keys() {
        map.insert(name.clone(), GgufTensorBinding::Tensor(name.clone()));
    }
    Ok(map)
}

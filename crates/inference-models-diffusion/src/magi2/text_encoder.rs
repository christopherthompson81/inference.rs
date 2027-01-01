//! MAGI-2 joint prompt & reference text conditioning (`Qwen3.5-27B`, `hidden_states[-3]`).
//!
//! Formats the exact SandAI MAGI-2 joint prompt message and provides the
//! `Magi2TextConditioner` abstraction for loading precomputed Qwen3.5-27B
//! features (`[L, 5120]`) or supplying custom encoders.

use std::path::{Path, PathBuf};

use inference_tensor::{DType, Device, Result, Tensor};

use crate::ltx2::open_safetensors;

/// Verbatim MAGI-2 conditioning rules header.
pub const RULES: &str = "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n\
audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n\
请结合参考素材理解后面的 User Prompt。\n\n";

pub const USER_PROMPT_LABEL: &str = "User Prompt:";
pub const USER_PROMPT_MARKER: &str = "User Prompt:\n";
pub const AUDIO_PLACEHOLDER: &str = "[音频素材]";
pub const MAX_PROMPT_TOKENS: usize = 16_384;
/// `hidden_states[-3]` of the 64 Qwen3.5-27B decoder layers.
pub const FEATURE_LAYER: usize = 61;
pub const FEATURE_DIM: usize = 5_120;

/// Reference media slot for joint prompt formatting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReferenceSlot {
    Image(PathBuf),
    Video(PathBuf),
    Audio(PathBuf),
}

/// Formats the MAGI-2 joint prompt text (matching `text_encoder.py`).
pub fn format_joint_prompt(prompt: &str, refs: &[ReferenceSlot]) -> String {
    let mut out = String::from(RULES);
    let mut img_n = 0usize;
    let mut vid_n = 0usize;
    let mut aud_n = 0usize;
    for (idx, slot) in refs.iter().enumerate() {
        let ordinal = idx + 1;
        match slot {
            ReferenceSlot::Image(_) => {
                img_n += 1;
                out.push_str(&format!("ref_{ordinal} / figure_{img_n}: <image>\n"));
            }
            ReferenceSlot::Video(_) => {
                vid_n += 1;
                out.push_str(&format!("ref_{ordinal} / video_{vid_n}: <video>\n"));
            }
            ReferenceSlot::Audio(_) => {
                aud_n += 1;
                out.push_str(&format!(
                    "ref_{ordinal} / audio_{aud_n}: {AUDIO_PLACEHOLDER}\n"
                ));
            }
        }
    }
    out.push_str(USER_PROMPT_MARKER);
    out.push_str(prompt);
    out
}

/// Produces `[L, text_in_channels]` prompt features for the MAGI-2 DiT.
pub trait Magi2TextConditioner {
    fn encode(
        &self,
        prompt: &str,
        refs: &[ReferenceSlot],
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor>;
}

/// Loads precomputed `[L, C]` Qwen3.5-27B features from a `.safetensors` file.
pub struct PrecomputedTextConditioner {
    path: PathBuf,
    expected_dim: usize,
}

impl PrecomputedTextConditioner {
    pub fn new(path: impl Into<PathBuf>, expected_dim: usize) -> Self {
        Self {
            path: path.into(),
            expected_dim,
        }
    }

    pub fn load_tensor(path: &Path, dtype: DType, device: &Device) -> Result<Tensor> {
        let raw = std::fs::read(path).map_err(inference_tensor::Error::wrap)?;
        let st = safetensors::SafeTensors::deserialize(&raw)
            .map_err(|e| inference_tensor::Error::Msg(format!("safetensors error: {e}")))?;
        let key = ["text", "text_embeds", "hidden_states", "prompt_embeds"]
            .into_iter()
            .find(|k| st.tensor(k).is_ok())
            .map(str::to_string)
            .or_else(|| st.names().first().map(|s| (*s).to_string()))
            .ok_or_else(|| {
                inference_tensor::Error::Msg(format!("no tensors found in {}", path.display()))
            })?;
        let shape = st
            .tensor(&key)
            .map_err(|e| inference_tensor::Error::Msg(format!("tensor {key}: {e}")))?
            .shape()
            .to_vec();
        let vb = open_safetensors(path, dtype, device)?;
        let t = vb.get(shape.as_slice(), &key)?;
        if t.rank() == 3 && t.dim(0)? == 1 {
            t.squeeze(0)
        } else if t.rank() == 2 {
            Ok(t)
        } else {
            inference_tensor::bail!(
                "expected 2D [L, C] or [1, L, C] text embeddings in {}, got {:?}",
                path.display(),
                t.dims()
            );
        }
    }
}

impl Magi2TextConditioner for PrecomputedTextConditioner {
    fn encode(
        &self,
        _prompt: &str,
        _refs: &[ReferenceSlot],
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let t = Self::load_tensor(&self.path, dtype, device)?;
        let dim = t.dim(1)?;
        if dim != self.expected_dim {
            inference_tensor::bail!(
                "precomputed text feature dim {dim} != expected {}",
                self.expected_dim
            );
        }
        Ok(t)
    }
}

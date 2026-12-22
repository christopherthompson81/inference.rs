//! GE2E-style speaker voice encoder (`ve.safetensors`):
//! Multi-layer LSTM over 40-bin mel features at 16 kHz, producing a 256-d
//! L2-normalized speaker embedding averaged over partial windows.

use std::sync::Arc;

use inference_quant::{QuantMethod, ShardedVarBuilder, linear};
use inference_tensor::{DType, Device, Result, Tensor, nn::ops};
use serde::{Deserialize, Serialize};

fn default_num_mels() -> usize {
    40
}
fn default_hidden_size() -> usize {
    256
}
fn default_embed_dim() -> usize {
    256
}
fn default_num_layers() -> usize {
    3
}
fn default_partial_frames() -> usize {
    160
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceEncoderConfig {
    #[serde(default = "default_num_mels")]
    pub num_mels: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_embed_dim")]
    pub embed_dim: usize,
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    #[serde(default = "default_partial_frames")]
    pub partial_frames: usize,
}

impl Default for VoiceEncoderConfig {
    fn default() -> Self {
        Self {
            num_mels: default_num_mels(),
            hidden_size: default_hidden_size(),
            embed_dim: default_embed_dim(),
            num_layers: default_num_layers(),
            partial_frames: default_partial_frames(),
        }
    }
}

struct LstmCell {
    w_ih: Arc<dyn QuantMethod>,
    w_hh: Arc<dyn QuantMethod>,
    hidden_size: usize,
}

impl LstmCell {
    fn load(in_dim: usize, hidden_size: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            w_ih: linear(in_dim, hidden_size * 4, &None, vb.pp("ih"))?,
            w_hh: linear(hidden_size, hidden_size * 4, &None, vb.pp("hh"))?,
            hidden_size,
        })
    }

    fn forward_step(&self, x: &Tensor, h: &Tensor, c: &Tensor) -> Result<(Tensor, Tensor)> {
        let gates = (self.w_ih.forward(x)? + self.w_hh.forward(h)?)?;
        let d = self.hidden_size;
        let i = ops::sigmoid(&gates.narrow(1, 0, d)?)?;
        let f = ops::sigmoid(&gates.narrow(1, d, d)?)?;
        let g = gates.narrow(1, d * 2, d)?.tanh()?;
        let o = ops::sigmoid(&gates.narrow(1, d * 3, d)?)?;
        let c_next = ((f * c)? + (i * g)?)?;
        let h_next = (o * c_next.tanh()?)?;
        Ok((h_next, c_next))
    }
}

/// GE2E LSTM speaker voice encoder producing L2-normalized embeddings.
pub struct VoiceEncoder {
    cfg: VoiceEncoderConfig,
    layers: Vec<LstmCell>,
    proj: Arc<dyn QuantMethod>,
    device: Device,
}

impl VoiceEncoder {
    pub fn load(cfg: &VoiceEncoderConfig, vb: ShardedVarBuilder, device: &Device) -> Result<Self> {
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let in_dim = if i == 0 {
                cfg.num_mels
            } else {
                cfg.hidden_size
            };
            layers.push(LstmCell::load(
                in_dim,
                cfg.hidden_size,
                vb.pp("lstm").pp(i),
            )?);
        }
        let proj = linear(cfg.hidden_size, cfg.embed_dim, &None, vb.pp("proj"))?;
        Ok(Self {
            cfg: cfg.clone(),
            layers,
            proj,
            device: device.clone(),
        })
    }

    /// Encodes one mel window `[frames, num_mels]` into a raw `[embed_dim]` embedding.
    fn encode_window(&self, mel_window: &Tensor) -> Result<Tensor> {
        let frames = mel_window.dim(0)?;
        let mut hs: Vec<Tensor> = (0..self.layers.len())
            .map(|_| Tensor::zeros((1, self.cfg.hidden_size), DType::F32, &self.device))
            .collect::<Result<_>>()?;
        let mut cs: Vec<Tensor> = (0..self.layers.len())
            .map(|_| Tensor::zeros((1, self.cfg.hidden_size), DType::F32, &self.device))
            .collect::<Result<_>>()?;
        for t in 0..frames {
            let mut x = mel_window.narrow(0, t, 1)?.to_dtype(DType::F32)?;
            for (li, cell) in self.layers.iter().enumerate() {
                let (h_next, c_next) = cell.forward_step(&x, &hs[li], &cs[li])?;
                hs[li] = h_next.clone();
                cs[li] = c_next;
                x = h_next;
            }
        }
        let last_h = hs.last().cloned().unwrap();
        let emb = self.proj.forward(&last_h)?.relu()?.squeeze(0)?;
        l2_normalize(&emb)
    }

    /// Encodes mel spectrogram `[frames, num_mels]` into an L2-normalized `[embed_dim]`
    /// speaker embedding averaged across partial windows.
    pub fn encode_mel(&self, mel: &Tensor) -> Result<Tensor> {
        let frames = mel.dim(0)?;
        let win = self.cfg.partial_frames.max(1);
        let step = (win / 2).max(1);
        let mut parts = Vec::new();
        let mut start = 0usize;
        while start + win <= frames {
            parts.push(self.encode_window(&mel.narrow(0, start, win)?)?);
            start += step;
        }
        if parts.is_empty() {
            parts.push(self.encode_window(mel)?);
        }
        let mut sum = Tensor::zeros((self.cfg.embed_dim,), DType::F32, &self.device)?;
        for p in &parts {
            sum = (sum + p)?;
        }
        #[allow(clippy::cast_precision_loss)]
        let mean = (sum / parts.len() as f64)?;
        l2_normalize(&mean)
    }
}

fn l2_normalize(v: &Tensor) -> Result<Tensor> {
    let norm = v.to_dtype(DType::F32)?.sqr()?.sum_all()?.sqrt()?;
    let norm_val = norm.to_scalar::<f32>()?;
    if norm_val <= 1e-8 {
        return Ok(v.clone());
    }
    v.to_dtype(DType::F32)? / f64::from(norm_val)
}

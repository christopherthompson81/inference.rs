//! CAMPPlus x-vector speaker encoder: extracts a 192-d speaker embedding for S3Gen
//! conditioning from 80-bin fbank features at 16 kHz via mean+std statistics pooling.

use std::sync::Arc;

use inference_quant::{QuantMethod, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{DType, Module, Result, Tensor};
use serde::{Deserialize, Serialize};

use crate::layers::RmsNorm;

fn default_fbank_dim() -> usize {
    80
}
fn default_hidden_size() -> usize {
    256
}
fn default_xvec_dim() -> usize {
    192
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CampPlusConfig {
    #[serde(default = "default_fbank_dim")]
    pub fbank_dim: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_xvec_dim")]
    pub xvector_dim: usize,
}

impl Default for CampPlusConfig {
    fn default() -> Self {
        Self {
            fbank_dim: default_fbank_dim(),
            hidden_size: default_hidden_size(),
            xvector_dim: default_xvec_dim(),
        }
    }
}

/// Lightweight CAMPPlus x-vector extractor with temporal mean+std statistics pooling.
pub struct CampPlusEncoder {
    cfg: CampPlusConfig,
    in_proj: Arc<dyn QuantMethod>,
    norm: RmsNorm,
    out_proj: Arc<dyn QuantMethod>,
}

impl CampPlusEncoder {
    pub fn load(cfg: &CampPlusConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let in_proj = linear_no_bias(cfg.fbank_dim, cfg.hidden_size, &None, vb.pp("in_proj"))?;
        let norm = RmsNorm::new(cfg.hidden_size, 1e-6, vb.pp("norm"))?;
        let out_proj = linear_no_bias(
            cfg.hidden_size * 2,
            cfg.xvector_dim,
            &None,
            vb.pp("out_proj"),
        )?;
        Ok(Self {
            cfg: cfg.clone(),
            in_proj,
            norm,
            out_proj,
        })
    }

    pub fn config(&self) -> &CampPlusConfig {
        &self.cfg
    }

    /// Encodes fbank frames `[frames, fbank_dim]` into a `[xvector_dim]` speaker vector.
    pub fn encode_fbank(&self, fbank: &Tensor) -> Result<Tensor> {
        let h = self.norm.forward(&self.in_proj.forward(fbank)?.silu()?)?;
        let h_f32 = h.to_dtype(DType::F32)?;
        let mean = h_f32.mean_keepdim(0)?; // (1, hidden)
        let diff = h_f32.broadcast_sub(&mean)?;
        let var = diff.sqr()?.mean_keepdim(0)?;
        let std = (var + 1e-6)?.sqrt()?;
        let stats = Tensor::cat(&[mean, std], 1)?.to_dtype(h.dtype())?;
        self.out_proj.forward(&stats)?.squeeze(0)
    }
}

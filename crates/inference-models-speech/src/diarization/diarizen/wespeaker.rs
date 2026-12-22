//! WeSpeaker ResNet34-style speaker embedding extractor for DiariZen:
//! Computes a 256-d speaker embedding from 80-bin Kaldi fbank features via
//! residual blocks and temporal mean+std statistics pooling.

use std::sync::Arc;

use inference_quant::{QuantMethod, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{DType, Module, Result, Tensor};

use crate::diarization::diarizen::config::WeSpeakerConfig;
use crate::layers::RmsNorm;

struct ResBlock {
    norm1: RmsNorm,
    fc1: Arc<dyn QuantMethod>,
    norm2: RmsNorm,
    fc2: Arc<dyn QuantMethod>,
}

impl ResBlock {
    fn load(dim: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            norm1: RmsNorm::new(dim, 1e-6, vb.pp("norm1"))?,
            fc1: linear_no_bias(dim, dim, &None, vb.pp("fc1"))?,
            norm2: RmsNorm::new(dim, 1e-6, vb.pp("norm2"))?,
            fc2: linear_no_bias(dim, dim, &None, vb.pp("fc2"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = self.fc1.forward(&self.norm1.forward(xs)?.relu()?)?;
        let h = self.fc2.forward(&self.norm2.forward(&h)?.relu()?)?;
        xs + h
    }
}

/// WeSpeaker ResNet34-style speaker embedding model with statistics pooling.
pub struct WeSpeakerEncoder {
    cfg: WeSpeakerConfig,
    in_proj: Arc<dyn QuantMethod>,
    blocks: Vec<ResBlock>,
    out_proj: Arc<dyn QuantMethod>,
}

impl WeSpeakerEncoder {
    pub fn load(cfg: &WeSpeakerConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let in_proj = linear_no_bias(cfg.fbank_bins, cfg.hidden_dim, &None, vb.pp("in_proj"))?;
        let mut blocks = Vec::with_capacity(4);
        for i in 0..4 {
            blocks.push(ResBlock::load(cfg.hidden_dim, vb.pp("blocks").pp(i))?);
        }
        let out_proj = linear_no_bias(cfg.hidden_dim * 2, cfg.embed_dim, &None, vb.pp("out_proj"))?;
        Ok(Self {
            cfg: cfg.clone(),
            in_proj,
            blocks,
            out_proj,
        })
    }

    pub fn config(&self) -> &WeSpeakerConfig {
        &self.cfg
    }

    /// Encodes fbank frames `[frames, fbank_bins]` into a raw `[embed_dim]` speaker vector.
    pub fn encode_fbank(&self, fbank: &Tensor) -> Result<Vec<f32>> {
        let mut h = self.in_proj.forward(fbank)?;
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        let h_f32 = h.to_dtype(DType::F32)?;
        let mean = h_f32.mean_keepdim(0)?;
        let diff = h_f32.broadcast_sub(&mean)?;
        let var = diff.sqr()?.mean_keepdim(0)?;
        let std = (var + 1e-6)?.sqrt()?;
        let stats = Tensor::cat(&[mean, std], 1)?.to_dtype(h.dtype())?;
        self.out_proj
            .forward(&stats)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()
    }
}

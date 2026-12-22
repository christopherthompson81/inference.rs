//! Muse Spark audio tower: causal conv pyramid over the raw waveform with no spectrogram
//! and no attention. Each stage folds `patch_sizes[i]` samples into channels, projects, and
//! runs `depths[i]` residual blocks (depthwise causal conv, RMSNorm, GELU MLP), followed by
//! a final RMSNorm and linear projection directly into the text hidden size.

use inference_quant::{Convolution, ShardedVarBuilder};
use inference_tensor::nn::{Conv1d, Conv1dConfig, Linear, Module};
use inference_tensor::{DType, Result, Tensor};

use crate::{layers, layers::RmsNorm, utils::unvarbuilder::UnVarBuilder};

use super::config::MuseSparkAudioConfig;

struct CausalConvBlock {
    dw_conv: Conv1d,
    norm: RmsNorm,
    fc1: Linear,
    fc2: Linear,
    pad: usize,
}

impl CausalConvBlock {
    fn new(
        channels: usize,
        kernel_size: usize,
        mlp_ratio: usize,
        eps: f64,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let conv_cfg = Conv1dConfig {
            padding: 0,
            stride: 1,
            dilation: 1,
            groups: channels,
        };
        let dw_conv = layers::conv1d(channels, channels, kernel_size, conv_cfg, vb.pp("dw_conv"))?;
        let hidden = channels * mlp_ratio;
        Ok(Self {
            dw_conv,
            norm: RmsNorm::new(channels, eps, vb.pp("norm"))?,
            fc1: layers::linear(channels, hidden, vb.pp("fc1"))?,
            fc2: layers::linear(hidden, channels, vb.pp("fc2"))?,
            pad: kernel_size.saturating_sub(1),
        })
    }

    /// Input/output shape: `[batch, frames, channels]`.
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut h = xs.transpose(1, 2)?.contiguous()?;
        if self.pad > 0 {
            let (b, c, _) = h.dims3()?;
            let left = Tensor::zeros((b, c, self.pad), h.dtype(), h.device())?;
            h = Tensor::cat(&[left, h], 2)?.contiguous()?;
        }
        let conv = Convolution
            .forward_1d(&self.dw_conv, &h)?
            .transpose(1, 2)?
            .contiguous()?;
        let n = self.norm.forward(&conv)?;
        let mlp = self.fc2.forward(&self.fc1.forward(&n)?.gelu()?)?;
        xs + mlp
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("norm").add(&self.norm);
    }
}

struct AudioStage {
    patch_size: usize,
    proj: Linear,
    blocks: Vec<CausalConvBlock>,
}

impl AudioStage {
    fn new(
        in_channels: usize,
        out_channels: usize,
        patch_size: usize,
        depth: usize,
        cfg: &MuseSparkAudioConfig,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let proj = layers::linear(in_channels * patch_size, out_channels, vb.pp("proj"))?;
        let mut blocks = Vec::with_capacity(depth);
        for d in 0..depth {
            blocks.push(CausalConvBlock::new(
                out_channels,
                cfg.kernel_size,
                cfg.mlp_ratio,
                cfg.rms_norm_eps,
                vb.pp("blocks").pp(d),
            )?);
        }
        Ok(Self {
            patch_size: patch_size.max(1),
            proj,
            blocks,
        })
    }

    /// Input: `[batch, frames, in_channels]`, Output: `[batch, frames / patch_size, out_channels]`.
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, t, c) = xs.dims3()?;
        let p = self.patch_size;
        let frames = t / p;
        let usable = frames * p;
        let trimmed = if usable == t {
            xs.clone()
        } else {
            xs.narrow(1, 0, usable)?.contiguous()?
        };
        let folded = trimmed.reshape((b, frames, p * c))?;
        let mut h = self.proj.forward(&folded)?;
        for block in &self.blocks {
            h = block.forward(&h)?;
        }
        Ok(h)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        for (d, block) in self.blocks.iter().enumerate() {
            block.residual_tensors(uvb.pp("blocks").pp(d));
        }
    }
}

pub struct MuseSparkAudioTower {
    stages: Vec<AudioStage>,
    final_norm: RmsNorm,
    out_proj: Linear,
}

impl MuseSparkAudioTower {
    pub fn new(
        cfg: &MuseSparkAudioConfig,
        text_hidden_size: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let n_stages = cfg.patch_sizes.len();
        if cfg.channels.len() != n_stages || cfg.depths.len() != n_stages || n_stages == 0 {
            return Err(inference_tensor::Error::msg(
                "MuseSparkAudioConfig requires non-empty matching patch_sizes/channels/depths",
            ));
        }
        let mut stages = Vec::with_capacity(n_stages);
        let mut in_ch = cfg.input_channels;
        for i in 0..n_stages {
            let out_ch = cfg.channels[i];
            stages.push(AudioStage::new(
                in_ch,
                out_ch,
                cfg.patch_sizes[i],
                cfg.depths[i],
                cfg,
                vb.pp("stages").pp(i),
            )?);
            in_ch = out_ch;
        }
        let final_norm = RmsNorm::new(in_ch, cfg.rms_norm_eps, vb.pp("final_norm"))?;
        let out_proj = layers::linear(in_ch, text_hidden_size, vb.pp("out_proj"))?;
        Ok(Self {
            stages,
            final_norm,
            out_proj,
        })
    }

    /// Forward raw waveform `[batch, input_channels, samples]` -> `[batch * out_frames, text_hidden_size]`.
    pub fn forward(&self, waveform: &Tensor) -> Result<Tensor> {
        let mut h = waveform.transpose(1, 2)?.contiguous()?;
        for stage in &self.stages {
            h = stage.forward(&h)?;
        }
        let h = self.final_norm.forward(&h)?;
        let (b, t, c) = h.dims3()?;
        let out = self.out_proj.forward(&h.reshape((b * t, c))?)?;
        out.to_dtype(if waveform.dtype() == DType::F32 {
            DType::F32
        } else {
            out.dtype()
        })
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        for (i, stage) in self.stages.iter().enumerate() {
            stage.residual_tensors(uvb.pp("stages").pp(i));
        }
        uvb.pp("final_norm").add(&self.final_norm);
        uvb.to_safetensors()
    }
}

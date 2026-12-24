//! Muse Spark's ears: each stage folds samples into wider features and runs causal depthwise convolutions over them, with
//! no spectrogram and no attention.

use inference_quant::{Convolution, ShardedVarBuilder};
use inference_tensor::nn::{Conv1d, Conv1dConfig, Linear};
use inference_tensor::{Module, Result, Tensor};

use crate::{
    layers::{self, Activation, RmsNorm},
    utils::unvarbuilder::UnVarBuilder,
};

use super::config::MuseSparkAudioConfig;

struct ConvBlock {
    conv: Conv1d,
    norm: RmsNorm,
    fc1: Linear,
    fc2: Linear,
    act: Activation,
    pad: usize,
}

impl ConvBlock {
    fn new(cfg: &MuseSparkAudioConfig, width: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let depthwise = Conv1dConfig {
            groups: width,
            ..Default::default()
        };
        let inner = cfg.mlp_width(width);
        let kernel = cfg.conv_kernel_size;
        Ok(Self {
            conv: layers::conv1d(width, width, kernel, depthwise, vb.pp("conv"))?,
            norm: RmsNorm::new(width, cfg.rms_norm_eps, vb.pp("norm"))?,
            fc1: layers::linear(width, inner, vb.pp("mlp").pp("fc1"))?,
            fc2: layers::linear(inner, width, vb.pp("mlp").pp("fc2"))?,
            act: cfg.hidden_act,
            pad: kernel - 1,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let padded = xs.transpose(1, 2)?.pad_with_zeros(2, self.pad, 0)?;
        let mixed = Convolution
            .forward_1d(&self.conv, &padded.contiguous()?)?
            .transpose(1, 2)?
            .contiguous()?;
        let inner = self.fc1.forward(&self.norm.forward(&mixed)?)?;
        self.fc2.forward(&self.act.forward(&inner)?)? + xs
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("conv").add(&self.conv);
        uvb.pp("norm").add(&self.norm);
        uvb.pp("mlp").pp("fc1").add(&self.fc1);
        uvb.pp("mlp").pp("fc2").add(&self.fc2);
    }
}

struct Stage {
    patch: usize,
    proj: Linear,
    norm: RmsNorm,
    blocks: Vec<ConvBlock>,
}

impl Stage {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (batch, frames, width) = xs.dims3()?;
        let folded = xs.reshape((batch, frames / self.patch, self.patch * width))?;
        let xs = self.norm.forward(&self.proj.forward(&folded)?)?;
        self.blocks
            .iter()
            .try_fold(xs, |xs, block| block.forward(&xs))
    }
}

pub struct MuseSparkAudioTower {
    stages: Vec<Stage>,
    norm: RmsNorm,
    proj: Linear,
    post_proj_norm: RmsNorm,
}

impl MuseSparkAudioTower {
    pub fn new(cfg: &MuseSparkAudioConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let count = cfg.patch_sizes.len();
        if count == 0 || cfg.hidden_sizes.len() != count || cfg.depths.len() != count {
            inference_tensor::bail!(
                "each of Muse Spark's audio stages has a patch, width and depth"
            );
        }
        let mut input = 1;
        let mut stages = Vec::with_capacity(count);
        for (i, &patch) in cfg.patch_sizes.iter().enumerate() {
            let vb = vb.pp("layers").pp(i);
            let (width, embedder) = (cfg.hidden_sizes[i], vb.pp("patch_embedder"));
            stages.push(Stage {
                patch,
                proj: layers::linear(input * patch, width, embedder.pp("proj"))?,
                norm: RmsNorm::new(width, cfg.rms_norm_eps, embedder.pp("norm"))?,
                blocks: (0..cfg.depths[i])
                    .map(|block| ConvBlock::new(cfg, width, vb.pp("conv_blocks").pp(block)))
                    .collect::<Result<_>>()?,
            });
            input = width;
        }
        let out = cfg.out_hidden_size;
        Ok(Self {
            stages,
            norm: RmsNorm::new(input, cfg.rms_norm_eps, vb.pp("norm"))?,
            proj: layers::linear(input, out, vb.pp("proj"))?,
            post_proj_norm: RmsNorm::new(out, cfg.rms_norm_eps, vb.pp("post_proj_norm"))?,
        })
    }

    /// `(tokens, hidden)` of a `(1, samples)` waveform of whole tokens.
    pub fn forward(&self, waveform: &Tensor) -> Result<Tensor> {
        let xs = waveform
            .to_dtype(self.proj.weight().dtype())?
            .unsqueeze(2)?;
        let xs = self
            .stages
            .iter()
            .try_fold(xs, |xs, stage| stage.forward(&xs))?;
        let xs = self.proj.forward(&self.norm.forward(&xs)?)?;
        self.post_proj_norm.forward(&xs)?.squeeze(0)
    }

    pub fn add_residual(&self, uvb: &UnVarBuilder) {
        for (i, stage) in self.stages.iter().enumerate() {
            let uvb = uvb.pp("layers").pp(i);
            uvb.pp("patch_embedder").pp("proj").add(&stage.proj);
            uvb.pp("patch_embedder").pp("norm").add(&stage.norm);
            for (block, conv_block) in stage.blocks.iter().enumerate() {
                conv_block.add_residual(&uvb.pp("conv_blocks").pp(block));
            }
        }
        uvb.pp("norm").add(&self.norm);
        uvb.pp("proj").add(&self.proj);
        uvb.pp("post_proj_norm").add(&self.post_proj_norm);
    }
}

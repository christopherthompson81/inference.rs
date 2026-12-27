//! What LFM3 hears with: three halving convolutions, an LFM2 stack read left to right, and an MLP into LFM3's width.

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Conv2d, Conv2dConfig, Linear, Module};
use inference_tensor::{DType, Device, Result, Tensor};

use super::config::{AudioNames, ENCODER_STRIDE, EncoderConfig};
use crate::{
    lfm2_audio::{speech::stored_trunk, tower::NormedMlp},
    lfm2_bidirectional::{CausalState, HF_NAMES, LayerShape, Trunk, config_shapes},
    utils::unvarbuilder::UnVarBuilder,
};

const HALVING: Conv2dConfig = Conv2dConfig {
    stride: 2,
    padding: 1,
    dilation: 1,
    groups: 1,
};
const KERNEL: usize = 3;

struct Downsampler {
    conv_in: Conv2d,
    /// a convolution over each channel alone, then one across them
    halvings: [(Conv2d, Conv2d); 2],
    out: Linear,
}

impl Downsampler {
    fn new(cfg: &EncoderConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let channels = cfg.channels;
        let conv = |name: &str, shape: (usize, usize, usize, usize), config| -> Result<Conv2d> {
            let bias = vb.pp(name).get(shape.0, "bias")?;
            Ok(Conv2d::new(
                vb.pp(name).get(shape, "weight")?,
                Some(bias),
                config,
            ))
        };
        let depthwise = Conv2dConfig {
            groups: channels,
            ..HALVING
        };
        let halving = |alone: &str, across: &str| -> Result<(Conv2d, Conv2d)> {
            Ok((
                conv(alone, (channels, 1, KERNEL, KERNEL), depthwise)?,
                conv(across, (channels, channels, 1, 1), Conv2dConfig::default())?,
            ))
        };
        let (flat, width) = (channels * cfg.mels / ENCODER_STRIDE, cfg.stack.hidden_size);
        Ok(Self {
            conv_in: conv("conv_in", (channels, 1, KERNEL, KERNEL), HALVING)?,
            halvings: [
                halving("conv_mid", "lin_mid")?,
                halving("conv_end", "lin_end")?,
            ],
            out: Linear::new(
                vb.pp("lin_out")
                    .get((width, flat, 1), "weight")?
                    .squeeze(2)?,
                Some(vb.pp("lin_out").get(width, "bias")?),
            ),
        })
    }

    /// `(1, frames, mels)` as `(1, ceil(frames / 8), width)`.
    fn forward(&self, features: &Tensor) -> Result<Tensor> {
        let mut xs = features.transpose(1, 2)?.unsqueeze(1)?.contiguous()?;
        xs = self.conv_in.forward(&xs)?.silu()?;
        for (alone, across) in &self.halvings {
            xs = across.forward(&alone.forward(&xs)?)?.silu()?;
        }
        self.out
            .forward(&xs.flatten(1, 2)?.transpose(1, 2)?.contiguous()?)
    }

    fn residual_tensors(&self, uvb: &UnVarBuilder) -> Result<()> {
        let conv = |name: &str, conv: &Conv2d| {
            let uvb = uvb.pp(name);
            uvb.add_tensor("weight", conv.weight().clone());
            if let Some(bias) = conv.bias() {
                uvb.add_tensor("bias", bias.clone());
            }
        };
        let [(conv_mid, lin_mid), (conv_end, lin_end)] = &self.halvings;
        for (name, layer) in [
            ("conv_in", &self.conv_in),
            ("conv_mid", conv_mid),
            ("lin_mid", lin_mid),
            ("conv_end", conv_end),
            ("lin_end", lin_end),
        ] {
            conv(name, layer);
        }
        let uvb = uvb.pp("lin_out");
        uvb.add_tensor("weight", self.out.weight().unsqueeze(2)?);
        if let Some(bias) = self.out.bias() {
            uvb.add_tensor("bias", bias.clone());
        }
        Ok(())
    }
}

/// The encoder and the MLP, in f32 whatever the text model runs in.
pub struct AudioTower {
    downsampler: Downsampler,
    stack: Trunk,
    adapter: NormedMlp,
    names: AudioNames,
    /// the stack's tensors as the checkpoint names them
    stack_tensors: Vec<(String, Tensor)>,
}

impl AudioTower {
    pub fn new(cfg: &EncoderConfig, names: &AudioNames, vb: &ShardedVarBuilder) -> Result<Self> {
        let vb = vb.clone().set_dtype(DType::F32);
        let shapes = || -> Box<dyn Iterator<Item = LayerShape<'_>>> {
            Box::new(config_shapes(&cfg.stack).map(|shape| LayerShape {
                window: Some(cfg.window),
                ..shape
            }))
        };
        let (stack, stack_tensors) = stored_trunk(shapes, &HF_NAMES, &vb.pp(names.encoder))?;
        Ok(Self {
            downsampler: Downsampler::new(cfg, &vb.pp(names.downsample))?,
            stack,
            adapter: NormedMlp::new(&vb.pp(names.adapter), names.adapter_layers)?,
            names: *names,
            stack_tensors,
        })
    }

    pub fn device(&self) -> &Device {
        self.adapter.device()
    }

    /// One clip's `(1, frames, mels)` features as `(ceil(frames / 8), width)` embeddings.
    pub fn forward(&self, features: &Tensor) -> Result<Tensor> {
        let xs = self.downsampler.forward(features)?;
        let xs = self.stack.forward_causal(xs, &mut CausalState::default())?;
        self.adapter.forward(&xs.squeeze(0)?)
    }

    pub fn residual_tensors(&self, uvb: &UnVarBuilder) -> Result<()> {
        self.downsampler
            .residual_tensors(&uvb.pp(self.names.downsample))?;
        let stack = uvb.pp(self.names.encoder);
        stack.extend(self.stack_tensors.clone());
        self.stack.add_norm(&stack.pp("embedding_norm"));
        self.adapter
            .residual_tensors(&uvb.pp(self.names.adapter), self.names.adapter_layers);
        Ok(())
    }
}

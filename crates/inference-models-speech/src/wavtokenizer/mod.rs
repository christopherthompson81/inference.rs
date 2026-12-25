//! WavTokenizer's decoder, the 75 token a second codec of OuteTTS 0.2 and 0.3: a codebook, a ResNet with one attention,
//! ConvNeXt blocks and a Vocos head.

mod gguf;

use std::collections::HashMap;
use std::path::Path;

use inference_tensor::nn::{
    Conv1d, Conv1dConfig, GroupNorm, LayerNorm, Linear, Module, VarBuilder,
};
use inference_tensor::pickle::PthTensors;
use inference_tensor::{DType, Device, Result, Tensor};

use crate::bidirectional::Attention;
use crate::kokoro::dsp::istft_same;

pub use gguf::is_wavtokenizer_gguf;

pub const SAMPLE_RATE: usize = 24_000;
/// Samples of one token.
pub const HOP: usize = 320;
const STATE_DICT: &str = "model_state_dict";
const GROUPS: usize = 32;
const EPS: f64 = 1e-6;
// the norms have a row for each bandwidth the model was trained with, and its authors decode with the first
const BANDWIDTH: usize = 0;
// the head's logarithm of the largest magnitude, 100
const LOUDEST: f64 = 4.605_170_185_988_092;

fn conv(vb: &VarBuilder) -> Result<Conv1d> {
    let weight = vb.get_unchecked("weight")?;
    let config = Conv1dConfig {
        padding: weight.dim(2)? / 2,
        groups: if weight.dim(1)? == 1 {
            weight.dim(0)?
        } else {
            1
        },
        ..Default::default()
    };
    Ok(Conv1d::new(weight, Some(vb.get_unchecked("bias")?), config))
}

fn linear(vb: &VarBuilder) -> Result<Linear> {
    let (weight, bias) = (vb.get_unchecked("weight")?, vb.get_unchecked("bias")?);
    Ok(Linear::new(weight, Some(bias)))
}

fn group_norm(vb: &VarBuilder) -> Result<GroupNorm> {
    let (weight, bias) = (vb.get_unchecked("weight")?, vb.get_unchecked("bias")?);
    let channels = weight.dim(0)?;
    GroupNorm::new(weight, bias, channels, GROUPS, EPS)
}

fn bandwidth_norm(vb: &VarBuilder) -> Result<LayerNorm> {
    let row = |name| vb.pp(name).get_unchecked("weight")?.get(BANDWIDTH);
    Ok(LayerNorm::new(row("scale")?, row("shift")?, EPS))
}

struct ResNetBlock {
    norm1: GroupNorm,
    conv1: Conv1d,
    norm2: GroupNorm,
    conv2: Conv1d,
}

impl ResNetBlock {
    fn new(vb: &VarBuilder) -> Result<Self> {
        Ok(Self {
            norm1: group_norm(&vb.pp("norm1"))?,
            conv1: conv(&vb.pp("conv1"))?,
            norm2: group_norm(&vb.pp("norm2"))?,
            conv2: conv(&vb.pp("conv2"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let ys = self.conv1.forward(&self.norm1.forward(xs)?.silu()?)?;
        xs + self.conv2.forward(&self.norm2.forward(&ys)?.silu()?)?
    }
}

struct AttentionBlock {
    norm: GroupNorm,
    attention: Attention,
}

impl AttentionBlock {
    fn new(vb: &VarBuilder) -> Result<Self> {
        // convolutions of one step
        let read = |name| -> Result<Linear> {
            let vb = vb.pp(name);
            let weight = vb.get_unchecked("weight")?.squeeze(2)?;
            Ok(Linear::new(weight, Some(vb.get_unchecked("bias")?)))
        };
        Ok(Self {
            norm: group_norm(&vb.pp("norm"))?,
            attention: Attention {
                q: read("q")?,
                k: read("k")?,
                v: read("v")?,
                out: read("proj_out")?,
                heads: 1,
            },
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let ys = self.norm.forward(xs)?.transpose(1, 2)?.contiguous()?;
        xs + self.attention.forward(&ys, &ys)?.transpose(1, 2)?
    }
}

struct ConvNeXtBlock {
    dwconv: Conv1d,
    norm: LayerNorm,
    pwconv1: Linear,
    pwconv2: Linear,
    gamma: Tensor,
}

impl ConvNeXtBlock {
    fn new(vb: &VarBuilder) -> Result<Self> {
        Ok(Self {
            dwconv: conv(&vb.pp("dwconv"))?,
            norm: bandwidth_norm(&vb.pp("norm"))?,
            pwconv1: linear(&vb.pp("pwconv1"))?,
            pwconv2: linear(&vb.pp("pwconv2"))?,
            gamma: vb.get_unchecked("gamma")?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let ys = self.dwconv.forward(xs)?.transpose(1, 2)?;
        let ys = self.pwconv1.forward(&self.norm.forward(&ys)?)?;
        let ys = self.pwconv2.forward(&ys.gelu_erf()?)?;
        xs + ys.broadcast_mul(&self.gamma)?.transpose(1, 2)?
    }
}

pub struct WavTokenizer {
    codebook: Tensor,
    embed: Conv1d,
    resnet: [ResNetBlock; 4],
    attention: AttentionBlock,
    resnet_norm: GroupNorm,
    norm: LayerNorm,
    convnext: Vec<ConvNeXtBlock>,
    final_norm: LayerNorm,
    head: Linear,
}

impl WavTokenizer {
    /// The `decoder_model.pt` that OuteTTS's own code decodes with, or llama.cpp's GGUF of it.
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        if is_wavtokenizer_gguf(path) {
            let tensors = gguf::tensors(path, device)?;
            return Self::new(&VarBuilder::from_tensors(tensors, DType::F32, device));
        }
        let file = PthTensors::new(path, Some(STATE_DICT))?;
        let tensors = file
            .tensor_infos()
            .keys()
            .filter_map(|name| Some((name.clone(), file.get(name).transpose()?)))
            .map(|(name, tensor)| Ok((name, tensor?)))
            .collect::<Result<HashMap<_, _>>>()?;
        Self::new(&VarBuilder::from_tensors(tensors, DType::F32, device))
    }

    pub fn new(vb: &VarBuilder) -> Result<Self> {
        let backbone = vb.pp("backbone");
        let resnet = backbone.pp("pos_net");
        let block = |i: usize| ResNetBlock::new(&resnet.pp(i));
        let final_norm = backbone.pp("final_layer_norm");
        Ok(Self {
            codebook: vb.get_unchecked("codebook_weights")?,
            embed: conv(&backbone.pp("embed"))?,
            resnet: [block(0)?, block(1)?, block(3)?, block(4)?],
            attention: AttentionBlock::new(&resnet.pp(2))?,
            resnet_norm: group_norm(&resnet.pp(5))?,
            norm: bandwidth_norm(&backbone.pp("norm"))?,
            convnext: (0..)
                .map(|i| backbone.pp("convnext").pp(i))
                .take_while(|vb| vb.contains_tensor("gamma"))
                .map(|vb| ConvNeXtBlock::new(&vb))
                .collect::<Result<_>>()?,
            final_norm: LayerNorm::new(
                final_norm.get_unchecked("weight")?,
                final_norm.get_unchecked("bias")?,
                EPS,
            ),
            head: linear(&vb.pp("head").pp("out"))?,
        })
    }

    /// The codes it knows.
    pub fn codes(&self) -> usize {
        self.codebook.dims()[0]
    }

    /// `HOP` samples for each code.
    pub fn decode(&self, codes: &[u32]) -> Result<Vec<f32>> {
        let ids = Tensor::new(codes, self.codebook.device())?;
        let xs = self.codebook.index_select(&ids, 0)?.t()?.unsqueeze(0)?;
        let mut xs = self.embed.forward(&xs.contiguous()?)?;
        for (i, block) in self.resnet.iter().enumerate() {
            if i == self.resnet.len() / 2 {
                xs = self.attention.forward(&xs)?;
            }
            xs = block.forward(&xs)?;
        }
        let xs = self.resnet_norm.forward(&xs)?.transpose(1, 2)?;
        let mut xs = self.norm.forward(&xs)?.transpose(1, 2)?.contiguous()?;
        for block in &self.convnext {
            xs = block.forward(&xs)?;
        }
        let rows = self
            .head
            .forward(&self.final_norm.forward(&xs.transpose(1, 2)?)?)?
            .squeeze(0)?
            .t()?;
        let bins = rows.dim(0)? / 2;
        let magnitudes = rows.narrow(0, 0, bins)?.minimum(LOUDEST)?;
        let rows =
            Tensor::cat(&[&magnitudes, &rows.narrow(0, bins, bins)?], 0)?.to_vec2::<f32>()?;
        Ok(istft_same(&rows, 2 * (bins - 1), HOP))
    }
}

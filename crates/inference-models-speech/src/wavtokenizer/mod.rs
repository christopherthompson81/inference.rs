//! WavTokenizer decoder (75 token/s, 24 kHz) for OuteTTS 0.2 / 0.3 audio tokens.
//!
//! Maps discrete codebook tokens through a 1D conv stem, PosNet (GroupNorm ResNet +
//! self-attention), ConvNeXt backbone, and Vocos-style linear STFT head, reusing
//! Kokoro's [`crate::kokoro::dsp::istft`].

use inference_quant::ShardedVarBuilder;
use inference_tensor::{
    DType, Module, Result, Tensor,
    nn::{Conv1d, Conv1dConfig, Embedding, GroupNorm, LayerNorm, Linear},
};

use crate::kokoro::dsp::istft;
use crate::layers::{conv1d, group_norm, layer_norm, linear};

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct WavTokenizerConfig {
    #[serde(default = "default_codebook_size")]
    pub codebook_size: usize,
    #[serde(default = "default_codebook_dim")]
    pub codebook_dim: usize,
    #[serde(default = "default_dim")]
    pub dim: usize,
    #[serde(default = "default_intermediate_dim")]
    pub intermediate_dim: usize,
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    #[serde(default = "default_n_fft")]
    pub n_fft: usize,
    #[serde(default = "default_hop_length")]
    pub hop_length: usize,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: usize,
    #[serde(default = "default_group_norm_groups")]
    pub group_norm_groups: usize,
}

fn default_codebook_size() -> usize {
    4096
}
fn default_codebook_dim() -> usize {
    512
}
fn default_dim() -> usize {
    768
}
fn default_intermediate_dim() -> usize {
    2304
}
fn default_num_layers() -> usize {
    12
}
fn default_n_fft() -> usize {
    1280
}
fn default_hop_length() -> usize {
    320
}
fn default_sample_rate() -> usize {
    24_000
}
fn default_group_norm_groups() -> usize {
    32
}

impl Default for WavTokenizerConfig {
    fn default() -> Self {
        Self {
            codebook_size: default_codebook_size(),
            codebook_dim: default_codebook_dim(),
            dim: default_dim(),
            intermediate_dim: default_intermediate_dim(),
            num_layers: default_num_layers(),
            n_fft: default_n_fft(),
            hop_length: default_hop_length(),
            sample_rate: default_sample_rate(),
            group_norm_groups: default_group_norm_groups(),
        }
    }
}

struct ResNetBlock {
    norm1: GroupNorm,
    conv1: Conv1d,
    norm2: GroupNorm,
    conv2: Conv1d,
}

impl ResNetBlock {
    fn load(dim: usize, groups: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let cfg = Conv1dConfig {
            padding: 1,
            ..Default::default()
        };
        Ok(Self {
            norm1: group_norm(groups, dim, 1e-6, vb.pp("norm1"))?,
            conv1: conv1d(dim, dim, 3, cfg, vb.pp("conv1"))?,
            norm2: group_norm(groups, dim, 1e-6, vb.pp("norm2"))?,
            conv2: conv1d(dim, dim, 3, cfg, vb.pp("conv2"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = self.norm1.forward(xs)?.silu()?;
        let h = self.conv1.forward(&h)?;
        let h = self.norm2.forward(&h)?.silu()?;
        let h = self.conv2.forward(&h)?;
        xs + h
    }
}

struct PosNet {
    block1: ResNetBlock,
    block2: ResNetBlock,
    attn_norm: GroupNorm,
    attn_qkv: Conv1d,
    attn_out: Conv1d,
}

impl PosNet {
    fn load(dim: usize, groups: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            block1: ResNetBlock::load(dim, groups, vb.pp("block1"))?,
            block2: ResNetBlock::load(dim, groups, vb.pp("block2"))?,
            attn_norm: group_norm(groups, dim, 1e-6, vb.pp("attn_norm"))?,
            attn_qkv: conv1d(dim, dim * 3, 1, Conv1dConfig::default(), vb.pp("attn_qkv"))?,
            attn_out: conv1d(dim, dim, 1, Conv1dConfig::default(), vb.pp("attn_out"))?,
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = self.block1.forward(xs)?;
        let normed = self.attn_norm.forward(&h)?;
        let qkv = self.attn_qkv.forward(&normed)?;
        let (bs, c3, t) = qkv.dims3()?;
        let c = c3 / 3;
        let q = qkv.narrow(1, 0, c)?;
        let k = qkv.narrow(1, c, c)?;
        let v = qkv.narrow(1, 2 * c, c)?;
        let scale = 1.0 / (c as f64).sqrt();
        let scores = (q.transpose(1, 2)?.matmul(&k)? * scale)?;
        let probs = inference_tensor::nn::ops::softmax_last_dim(&scores)?;
        let attn = v.matmul(&probs.transpose(1, 2)?)?.reshape((bs, c, t))?;
        let h = (h + self.attn_out.forward(&attn)?)?;
        self.block2.forward(&h)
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
    fn load(dim: usize, inter: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let dw_cfg = Conv1dConfig {
            padding: 3,
            groups: dim,
            ..Default::default()
        };
        Ok(Self {
            dwconv: conv1d(dim, dim, 7, dw_cfg, vb.pp("dwconv"))?,
            norm: layer_norm(dim, 1e-6, vb.pp("norm"))?,
            pwconv1: linear(dim, inter, vb.pp("pwconv1"))?,
            pwconv2: linear(inter, dim, vb.pp("pwconv2"))?,
            gamma: vb.get(dim, "gamma")?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = self.dwconv.forward(xs)?.transpose(1, 2)?;
        let h = self.norm.forward(&h)?;
        let h = self.pwconv1.forward(&h)?.gelu()?;
        let h = self.pwconv2.forward(&h)?;
        let h = h.broadcast_mul(&self.gamma)?.transpose(1, 2)?;
        xs + h
    }
}

pub struct WavTokenizerDecoder {
    cfg: WavTokenizerConfig,
    codebook: Embedding,
    embed: Conv1d,
    posnet: PosNet,
    norm: LayerNorm,
    convnext: Vec<ConvNeXtBlock>,
    final_norm: LayerNorm,
    head: Linear,
}

impl WavTokenizerDecoder {
    pub fn load(cfg: &WavTokenizerConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let emb_w = vb
            .pp("codebook")
            .get((cfg.codebook_size, cfg.codebook_dim), "weight")?;
        let codebook = Embedding::new(emb_w, cfg.codebook_dim);
        let embed = conv1d(
            cfg.codebook_dim,
            cfg.dim,
            7,
            Conv1dConfig {
                padding: 3,
                ..Default::default()
            },
            vb.pp("backbone").pp("embed"),
        )?;
        let groups = cfg.group_norm_groups.min(cfg.dim).max(1);
        let posnet = PosNet::load(cfg.dim, groups, vb.pp("backbone").pp("posnet"))?;
        let norm = layer_norm(cfg.dim, 1e-6, vb.pp("backbone").pp("norm"))?;
        let mut convnext = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            convnext.push(ConvNeXtBlock::load(
                cfg.dim,
                cfg.intermediate_dim,
                vb.pp("backbone").pp("convnext").pp(i),
            )?);
        }
        let final_norm = layer_norm(cfg.dim, 1e-6, vb.pp("backbone").pp("final_layer_norm"))?;
        let head = linear(cfg.dim, cfg.n_fft + 2, vb.pp("head").pp("out"))?;
        Ok(Self {
            cfg: cfg.clone(),
            codebook,
            embed,
            posnet,
            norm,
            convnext,
            final_norm,
            head,
        })
    }

    pub fn config(&self) -> &WavTokenizerConfig {
        &self.cfg
    }

    /// Decode discrete audio token IDs `[t]` into 24 kHz mono PCM samples.
    pub fn decode(&self, tokens: &Tensor) -> Result<Vec<f32>> {
        let ids = tokens.unsqueeze(0)?.to_dtype(DType::U32)?;
        let mut x = self.codebook.forward(&ids)?.transpose(1, 2)?;
        x = self.embed.forward(&x)?;
        x = self.posnet.forward(&x)?;
        x = self.norm.forward(&x.transpose(1, 2)?)?.transpose(1, 2)?;
        for blk in &self.convnext {
            x = blk.forward(&x)?;
        }
        let h = self.final_norm.forward(&x.transpose(1, 2)?)?;
        let stft = self
            .head
            .forward(&h)?
            .squeeze(0)?
            .transpose(0, 1)?
            .to_vec2::<f32>()?;
        Ok(istft(&stft, self.cfg.n_fft, self.cfg.hop_length))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_quant::ShardedSafeTensors;
    use inference_tensor::Device;
    use std::collections::HashMap;

    #[test]
    fn wavtokenizer_tiny_decodes_tokens_to_pcm() -> Result<()> {
        let device = Device::Cpu;
        let cfg = WavTokenizerConfig {
            codebook_size: 16,
            codebook_dim: 8,
            dim: 8,
            intermediate_dim: 16,
            num_layers: 1,
            n_fft: 32,
            hop_length: 8,
            sample_rate: 24_000,
            group_norm_groups: 2,
        };
        let z = |s: &[usize]| Tensor::zeros(s, DType::F32, &device).unwrap();
        let o = |s: &[usize]| Tensor::ones(s, DType::F32, &device).unwrap();

        let mut t = HashMap::new();
        t.insert("codebook.weight".into(), z(&[16, 8]));
        t.insert("backbone.embed.weight".into(), z(&[8, 8, 7]));
        t.insert("backbone.embed.bias".into(), z(&[8]));
        for blk in ["block1", "block2"] {
            let p = format!("backbone.posnet.{blk}");
            t.insert(format!("{p}.norm1.weight"), o(&[8]));
            t.insert(format!("{p}.norm1.bias"), z(&[8]));
            t.insert(format!("{p}.conv1.weight"), z(&[8, 8, 3]));
            t.insert(format!("{p}.conv1.bias"), z(&[8]));
            t.insert(format!("{p}.norm2.weight"), o(&[8]));
            t.insert(format!("{p}.norm2.bias"), z(&[8]));
            t.insert(format!("{p}.conv2.weight"), z(&[8, 8, 3]));
            t.insert(format!("{p}.conv2.bias"), z(&[8]));
        }
        t.insert("backbone.posnet.attn_norm.weight".into(), o(&[8]));
        t.insert("backbone.posnet.attn_norm.bias".into(), z(&[8]));
        t.insert("backbone.posnet.attn_qkv.weight".into(), z(&[24, 8, 1]));
        t.insert("backbone.posnet.attn_qkv.bias".into(), z(&[24]));
        t.insert("backbone.posnet.attn_out.weight".into(), z(&[8, 8, 1]));
        t.insert("backbone.posnet.attn_out.bias".into(), z(&[8]));
        t.insert("backbone.norm.weight".into(), o(&[8]));
        t.insert("backbone.norm.bias".into(), z(&[8]));
        t.insert("backbone.convnext.0.dwconv.weight".into(), z(&[8, 1, 7]));
        t.insert("backbone.convnext.0.dwconv.bias".into(), z(&[8]));
        t.insert("backbone.convnext.0.norm.weight".into(), o(&[8]));
        t.insert("backbone.convnext.0.norm.bias".into(), z(&[8]));
        t.insert("backbone.convnext.0.pwconv1.weight".into(), z(&[16, 8]));
        t.insert("backbone.convnext.0.pwconv1.bias".into(), z(&[16]));
        t.insert("backbone.convnext.0.pwconv2.weight".into(), z(&[8, 16]));
        t.insert("backbone.convnext.0.pwconv2.bias".into(), z(&[8]));
        t.insert("backbone.convnext.0.gamma".into(), o(&[8]));
        t.insert("backbone.final_layer_norm.weight".into(), o(&[8]));
        t.insert("backbone.final_layer_norm.bias".into(), z(&[8]));
        t.insert("head.out.weight".into(), z(&[34, 8]));
        t.insert("head.out.bias".into(), z(&[34]));

        let vb = ShardedSafeTensors::wrap(t, DType::F32, device.clone());
        let decoder = WavTokenizerDecoder::load(&cfg, vb)?;
        let tokens = Tensor::from_vec(vec![0u32, 3, 7, 15], 4, &device)?;
        let pcm = decoder.decode(&tokens)?;
        assert!(!pcm.is_empty());
        assert!(pcm.iter().all(|s| s.is_finite()));
        Ok(())
    }
}
